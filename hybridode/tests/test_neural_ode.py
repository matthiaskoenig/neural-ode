"""The NeuralODE-Proxy (variant D): the variant switch, the initial value, the solver, runs and files.

The network file is the same as the one of the SimpleNN-Proxy: it describes the network and its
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
from hybridode.data.dataset import SyntheticData
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.setup.io.load import load
from hybridode.setup.variants import build
from hybridode.setup.variants.base import TrainedModel
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.fit import is_trainable
from hybridode.tuning.objective import objective
from hybridode.tuning.train import train

from .conftest import NETWORKS, write_network

SOURCE = "network.toml"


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
    small_config: DataConfig, ode_learning: LearningConfig, small_synthetic: SyntheticData
) -> TrainedModel:
    return build(small_config, ode_learning, small_synthetic, "d_neural_ode")


def test_the_variant_chooses_the_model_not_the_network_file(
    small_config: DataConfig,
    small_learning: LearningConfig,
    small_synthetic: SyntheticData,
) -> None:
    """One network file serves every variant; `b_simple_nn` is the default."""
    simple = build(small_config, small_learning, small_synthetic)
    ode = build(small_config, small_learning, small_synthetic, "d_neural_ode")
    assert isinstance(simple, TrainedModel) and simple.predictor.output == "b_simple_nn"
    assert isinstance(ode, TrainedModel) and ode.predictor.output == "d_neural_ode"
    # the same hidden layers, only the number of inputs and outputs differs
    assert [layer.out_features for layer in ode.predictor.network.layers[:-1]] == [
        layer.out_features for layer in simple.predictor.network.layers[:-1]
    ]
    with pytest.raises(ConfigError, match="variant must be one of"):
        build(small_config, small_learning, small_synthetic, "recurrent")


def test_the_start_is_the_exact_initial_value(
    ode_model: TrainedModel, small_synthetic: SyntheticData
) -> None:
    """At the first time every patient starts at its exact initial value (not trained)."""
    assert small_synthetic.u0_names == small_synthetic.y_names
    prediction = ode_model.predictor.predict(
        jnp.asarray(small_synthetic.times[:1]), jnp.asarray(small_synthetic.x)
    )
    assert prediction.shape == (len(small_synthetic.x), 1, len(small_synthetic.y_names))
    np.testing.assert_allclose(prediction[:, 0], small_synthetic.u0, rtol=1e-9, atol=1e-9)
    assert not is_trainable(ode_model.predictor.initial)


def test_prediction_for_times_in_any_order(ode_model: TrainedModel, small_synthetic: SyntheticData) -> None:
    times, x = jnp.asarray(small_synthetic.times), jnp.asarray(small_synthetic.x[:3])
    order = np.random.default_rng(0).permutation(len(times))
    shuffled = ode_model.predictor.predict(times[order], x)
    np.testing.assert_allclose(
        shuffled, ode_model.predictor.predict(times, x)[:, order], rtol=1e-6, atol=1e-9
    )


def test_time_before_the_first_sampling_time_is_an_error(
    ode_model: TrainedModel, small_synthetic: SyntheticData
) -> None:
    with pytest.raises(Exception, match="predicts only times"):
        ode_model.predictor.predict(jnp.asarray([-1.0, 5.0]), jnp.asarray(small_synthetic.x[:2]))


def test_gradients_are_finite(ode_model: TrainedModel, small_synthetic: SyntheticData) -> None:
    """The loss is differentiated through the solver, for the network and for the error model."""
    part = small_synthetic.subset("train")
    args = (jnp.asarray(small_synthetic.times), jnp.asarray(part.x[:8]), jnp.asarray(part.y[:8]))
    grads = eqx.filter_grad(lambda m: objective(m, *args, jnp.asarray(part.mask[:8])))(ode_model)
    leaves = jax.tree.leaves(eqx.filter(grads, is_trainable))
    assert leaves and all(np.all(np.isfinite(leaf)) for leaf in leaves)
    assert any(np.any(leaf != 0) for leaf in leaves)


def test_the_right_hand_side_is_autonomous(small_synthetic: SyntheticData, ode_model: TrainedModel) -> None:
    """The time is never an input of the network: the field is the same at every time."""
    n_observables, n_field = len(small_synthetic.y_names), len(small_synthetic.parameter_names)
    # the initial value Agut is an observable, so only the varying parameters come in next to the state
    assert ode_model.predictor.network.layers[0].in_features == n_observables + n_field
    state, scaled_x = jnp.linspace(-1.0, 1.0, n_observables), jnp.linspace(0.5, -0.5, n_field)
    early, late = (ode_model.predictor._field(jnp.asarray(t), state, scaled_x) for t in (0.0, 0.9))
    np.testing.assert_array_equal(early, late)
    assert not hasattr(ode_model.predictor, "time_input")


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
    run = train(small_config, ode_learning, variant="d_neural_ode")
    assert run.parent == runs / small_config.name / ode_learning.name / "d_neural_ode"
    record = json.loads((run / "run.json").read_text())
    assert record["variant"] == "d_neural_ode" and "output" not in record
    assert {path.name for path in run.iterdir()} >= {"weights.eqx", "log.csv", "metrics.json", "learning.png"}
    metrics = json.loads((run / "metrics.json").read_text())
    # the amount eliminated is the monotone state which makes the autonomous field representable
    for name in ("C", "E", "Aelim"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.6, name
    assert isinstance(load(run)[3], TrainedModel)
    (run / "metrics.json").unlink()
    assert diagnose(run) == metrics
    # the three horizons run one after the other and the last ends with L-BFGS on the whole curve
    steps = [int(line.split(",")[0]) for line in (run / "log.csv").read_text().splitlines()[1:]]
    assert steps == sorted(steps) and steps[-1] == ode_learning.training.adam_steps + 30
    assert (run / "log.csv").read_text().splitlines()[-1].split(",")[1] == "lbfgs"


def test_the_mechanistic_variant_is_fitted_not_trained(
    small_config: DataConfig, ode_learning: LearningConfig
) -> None:
    with pytest.raises(ConfigError, match="is fitted"):
        train(small_config, ode_learning, variant="a_mechanistic")


def test_command_line(small_data: Path, ode_network: Path, runs: Path, capsys: pytest.CaptureFixture) -> None:
    main(["train", str(small_data), str(ode_network), "--variant", "d_neural_ode"])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "network" / "d_neural_ode").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["train", str(small_data), str(ode_network), "--variant", "recurrent"])
    assert "invalid choice: 'recurrent'" in capsys.readouterr().err
