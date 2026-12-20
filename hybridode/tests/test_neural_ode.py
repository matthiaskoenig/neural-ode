"""The NeuralODE-Surrogate (B1): the variant switch, the initial value, the solver, runs and files.

The network file is the same as the one of the SimpleNN-Surrogate: it describes the network and its
training, and the variant says how the network is used.
"""

import json
import re
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.cli import main
from hybridode.data.config import ConfigError, DataConfig
from hybridode.data.dataset import Panel
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.setup.load import load
from hybridode.setup.variants import build
from hybridode.setup.variants.neural_ode_surrogate import NeuralODESurrogate
from hybridode.setup.variants.simple_nn_surrogate import SimpleNNSurrogate
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.fit import is_trainable
from hybridode.tuning.objective import objective
from hybridode.tuning.train import train

from .conftest import NETWORKS, write_network

SOURCE = "mlp_32x2_nll.toml"


@pytest.fixture(scope="session")
def ode_network(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The shared network file with a short training and a growing horizon."""
    return write_network(
        tmp_path_factory.mktemp("ode"),
        SOURCE,
        adam_steps=900,
        lbfgs_steps=30,
        eval_every=100,
        batch_size=16,
        loss='"mse"',
        horizons="[0.25, 0.5, 1.0]",
    )


@pytest.fixture(scope="session")
def ode_learning(ode_network: Path) -> LearningConfig:
    return read_learning_config(ode_network)


@pytest.fixture(scope="session")
def ode_model(
    small_config: DataConfig, ode_learning: LearningConfig, small_panel: Panel
) -> NeuralODESurrogate:
    return build(small_config, ode_learning, small_panel, "neural_ode")


def test_the_variant_chooses_the_model_not_the_network_file(
    small_config: DataConfig,
    small_learning: LearningConfig,
    small_panel: Panel,
) -> None:
    """One network file serves every variant; `simple_nn` is the default, as before."""
    simple = build(small_config, small_learning, small_panel)
    ode = build(small_config, small_learning, small_panel, "neural_ode")
    assert isinstance(simple, SimpleNNSurrogate) and simple.network.output == "pointwise"
    assert isinstance(ode, NeuralODESurrogate) and ode.network.output == "neural_ode"
    # the same hidden layers, only the number of inputs and outputs differs
    assert [layer.out_features for layer in ode.network.network.layers[:-1]] == [
        layer.out_features for layer in simple.network.network.layers[:-1]
    ]
    with pytest.raises(ConfigError, match="variant must be one of"):
        build(small_config, small_learning, small_panel, "recurrent")


def test_initial_value_is_the_mean_of_the_first_measurements(
    ode_model: NeuralODESurrogate, small_panel: Panel
) -> None:
    """At the first time every patient starts at the mean of the training measurements (not trained)."""
    train_panel = small_panel.subset("train")
    expected = np.nanmean(np.where(train_panel.mask[:, 0], train_panel.y[:, 0], np.nan), axis=0)
    prediction = ode_model.network.predict(jnp.asarray(small_panel.times[:1]), jnp.asarray(small_panel.x))
    assert prediction.shape == (len(small_panel.x), 1, len(small_panel.y_names))
    np.testing.assert_allclose(prediction[:, 0], np.tile(expected, (len(small_panel.x), 1)), rtol=1e-9)
    assert not is_trainable(ode_model.network.initial)


def test_prediction_for_times_in_any_order(ode_model: NeuralODESurrogate, small_panel: Panel) -> None:
    times, x = jnp.asarray(small_panel.times), jnp.asarray(small_panel.x[:3])
    order = np.random.default_rng(0).permutation(len(times))
    shuffled = ode_model.network.predict(times[order], x)
    np.testing.assert_allclose(shuffled, ode_model.network.predict(times, x)[:, order], rtol=1e-6, atol=1e-9)


def test_time_before_the_first_sampling_time_is_an_error(
    ode_model: NeuralODESurrogate, small_panel: Panel
) -> None:
    with pytest.raises(Exception, match="predicts only times"):
        ode_model.network.predict(jnp.asarray([-1.0, 5.0]), jnp.asarray(small_panel.x[:2]))


def test_gradients_are_finite(ode_model: NeuralODESurrogate, small_panel: Panel) -> None:
    """The loss is differentiated through the solver, for the network and for the error model."""
    part = small_panel.subset("train")
    args = (jnp.asarray(small_panel.times), jnp.asarray(part.x[:8]), jnp.asarray(part.y[:8]))
    grads = eqx.filter_grad(lambda m: objective(m, *args, jnp.asarray(part.mask[:8])))(ode_model)
    leaves = jax.tree.leaves(eqx.filter(grads, is_trainable))
    assert leaves and all(np.all(np.isfinite(leaf)) for leaf in leaves)
    assert any(np.any(leaf != 0) for leaf in leaves)


def test_the_right_hand_side_is_autonomous(small_panel: Panel, ode_model: NeuralODESurrogate) -> None:
    """The time is never an input of the network: the field is the same at every time."""
    n_observables, n_inputs = len(small_panel.y_names), len(small_panel.x_names)
    assert ode_model.network.network.layers[0].in_features == n_observables + n_inputs
    state, scaled_x = jnp.linspace(-1.0, 1.0, n_observables), jnp.linspace(0.5, -0.5, n_inputs)
    early, late = (ode_model.network._field(jnp.asarray(t), state, scaled_x) for t in (0.0, 0.9))
    np.testing.assert_array_equal(early, late)
    assert not hasattr(ode_model.network, "time_input")


def test_a_network_file_which_asks_for_the_time_is_an_error(tmp_path: Path) -> None:
    text = (NETWORKS / SOURCE).read_text().replace("[network]\n", "[network]\ntime_input = true\n", 1)
    assert "time_input" in text
    path = tmp_path / "old.toml"
    path.write_text(text)
    with pytest.raises(ConfigError, match="time_input was removed"):
        read_learning_config(path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("horizons = [0.5, 0.25, 1.0]", "must increase"),
        ("horizons = [0.5, 0.75]", "end with 1"),
    ],
)
def test_invalid_settings_are_errors(ode_network: Path, tmp_path: Path, text: str, message: str) -> None:
    key = text.split(" =")[0]
    content = re.sub(rf"^{key} = .*$", text, ode_network.read_text(), flags=re.MULTILINE)
    path = tmp_path / "invalid.toml"
    path.write_text(content)
    with pytest.raises(ConfigError, match=message):
        read_learning_config(path)


def test_ode_run(small_config: DataConfig, ode_learning: LearningConfig, runs: Path) -> None:
    """Training, saving, loading and evaluating a run: the files, the folder and the accuracy."""
    run = train(small_config, ode_learning, variant="neural_ode")
    assert run.parent == runs / small_config.name / ode_learning.name / "neural_ode"
    record = json.loads((run / "run.json").read_text())
    assert record["variant"] == "neural_ode" and "output" not in record
    assert {path.name for path in run.iterdir()} >= {"weights.eqx", "log.csv", "metrics.json", "learning.png"}
    metrics = json.loads((run / "metrics.json").read_text())
    # the amount eliminated is the monotone state which makes the autonomous field representable
    for name in ("C", "E", "Aelim"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.9, name
    assert isinstance(load(run)[3], NeuralODESurrogate)
    (run / "metrics.json").unlink()
    assert diagnose(run) == metrics
    # the three horizons run one after the other and the last ends with L-BFGS on the whole curve
    steps = [int(line.split(",")[0]) for line in (run / "log.csv").read_text().splitlines()[1:]]
    assert steps == sorted(steps) and steps[-1] == ode_learning.training.adam_steps + 30
    assert (run / "log.csv").read_text().splitlines()[-1].split(",")[1] == "lbfgs"


def test_output_form_is_for_the_simple_nn_surrogate(
    small_config: DataConfig, ode_learning: LearningConfig
) -> None:
    with pytest.raises(ConfigError, match="output form"):
        train(small_config, ode_learning, variant="neural_ode", output="grid")


def test_command_line(small_data: Path, ode_network: Path, runs: Path, capsys: pytest.CaptureFixture) -> None:
    main(["train", str(small_data), str(ode_network), "--variant", "neural_ode"])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "mlp_32x2_nll" / "neural_ode").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["train", str(small_data), str(ode_network), "--variant", "recurrent"])
    assert "invalid choice: 'recurrent'" in capsys.readouterr().err
