"""The LatentODE-Surrogate (B2): the three networks, the learned initial value, runs and files.

The network file is the same as the one of the other variants: it describes the network and its
training, and the variant says how the network is used. Only `latent_size` is read by this variant
alone, and it says how many components the latent state has, not how large the networks are.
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
from hybridode.setup.nn.latent_ode import DECODER_SCALE
from hybridode.setup.variants import build
from hybridode.setup.variants.latent_ode_surrogate import LatentODESurrogate
from hybridode.setup.variants.neural_ode_surrogate import NeuralODESurrogate
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.fit import is_trainable
from hybridode.tuning.objective import objective
from hybridode.tuning.train import train

from .conftest import write_network

SOURCE = "mlp_32x2_nll.toml"


@pytest.fixture(scope="session")
def latent_network(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The shared network file with a short training and a growing horizon."""
    return write_network(
        tmp_path_factory.mktemp("latent"),
        SOURCE,
        adam_steps=900,
        lbfgs_steps=30,
        eval_every=100,
        batch_size=16,
        loss='"mse"',
        horizons="[0.25, 0.5, 1.0]",
    )


@pytest.fixture(scope="session")
def latent_learning(latent_network: Path) -> LearningConfig:
    return read_learning_config(latent_network)


@pytest.fixture(scope="session")
def latent_model(
    small_config: DataConfig, latent_learning: LearningConfig, small_panel: Panel
) -> LatentODESurrogate:
    return build(small_config, latent_learning, small_panel, "latent_ode")


def test_the_variant_chooses_the_model_not_the_network_file(
    small_config: DataConfig, small_learning: LearningConfig, small_panel: Panel
) -> None:
    """One network file serves every variant, and the hidden layers are the same in all of them."""
    latent = build(small_config, small_learning, small_panel, "latent_ode")
    ode = build(small_config, small_learning, small_panel, "neural_ode")
    assert isinstance(latent, LatentODESurrogate) and latent.network.output == "latent_ode"
    assert isinstance(ode, NeuralODESurrogate)
    hidden = [layer.out_features for layer in ode.network.network.layers[:-1]]
    for part in (latent.network.encoder, latent.network.network, latent.network.decoder):
        assert [layer.out_features for layer in part.layers[:-1]] == hidden


def test_the_latent_size_shapes_the_three_networks(
    latent_model: LatentODESurrogate, latent_learning: LearningConfig, small_panel: Panel
) -> None:
    """The encoder writes the latent state, the right-hand side its derivative, the decoder reads it."""
    network = latent_model.network
    n_latent = latent_learning.network.latent_size
    n_inputs, n_observables = len(small_panel.x_names), len(small_panel.y_names)
    assert network.encoder.layers[0].in_features == n_inputs
    assert network.encoder.layers[-1].out_features == n_latent
    assert network.network.layers[0].in_features == n_latent + n_inputs + 1
    assert network.network.layers[-1].out_features == n_latent
    assert network.decoder.layers[0].in_features == n_latent
    assert network.decoder.layers[-1].out_features == n_observables


def test_the_decoder_starts_small_so_the_first_curves_are_flat(
    latent_model: LatentODESurrogate, small_panel: Panel
) -> None:
    """Small, not zero: a zero last layer would cut the gradient to the encoder and the field."""
    last = latent_model.network.decoder.layers[-1]
    assert np.all(last.weight != 0.0)
    assert np.abs(np.asarray(last.weight)).max() < DECODER_SCALE
    curves = latent_model.network.predict(jnp.asarray(small_panel.times), jnp.asarray(small_panel.x[:4]))
    scale = np.asarray(latent_model.network.scale_out.scale)
    shift = np.asarray(latent_model.network.scale_out.shift)
    # the untrained curves stay within a tenth of a standard deviation of the mean of the measurements
    assert np.abs((np.asarray(curves) - shift) / scale).max() < 0.1


def test_the_initial_value_is_learned_and_depends_on_the_patient(
    latent_model: LatentODESurrogate, small_panel: Panel
) -> None:
    """Unlike B1, whose start is the mean of the measurements for everybody."""
    network = latent_model.network
    assert is_trainable(network.encoder.layers[0].weight)
    x = jnp.asarray(small_panel.x[:6])
    starts = jax.vmap(lambda row: network.encoder(network.scale_in(row)))(x)
    assert starts.shape == (6, network.encoder.layers[-1].out_features)
    # different patients start in different places of the latent space
    assert float(jnp.abs(starts - starts[0]).max()) > 0.0


def test_prediction_for_times_in_any_order(latent_model: LatentODESurrogate, small_panel: Panel) -> None:
    times, x = jnp.asarray(small_panel.times), jnp.asarray(small_panel.x[:3])
    order = np.random.default_rng(0).permutation(len(times))
    shuffled = latent_model.network.predict(times[order], x)
    expected = latent_model.network.predict(times, x)[:, order]
    np.testing.assert_allclose(shuffled, expected, rtol=1e-6, atol=1e-9)


def test_time_before_the_first_sampling_time_is_an_error(
    latent_model: LatentODESurrogate, small_panel: Panel
) -> None:
    with pytest.raises(Exception, match="predicts only times"):
        latent_model.network.predict(jnp.asarray([-1.0, 5.0]), jnp.asarray(small_panel.x[:2]))


def test_the_gradient_reaches_all_three_networks(
    latent_model: LatentODESurrogate, small_panel: Panel
) -> None:
    """The point of the small, non-zero decoder: encoder and right-hand side are trained from the start."""
    part = small_panel.subset("train")
    args = (jnp.asarray(small_panel.times), jnp.asarray(part.x[:8]), jnp.asarray(part.y[:8]))
    grads = eqx.filter_grad(lambda m: objective(m, *args, jnp.asarray(part.mask[:8])))(latent_model)
    leaves = jax.tree.leaves(eqx.filter(grads, is_trainable))
    assert leaves and all(np.all(np.isfinite(leaf)) for leaf in leaves)
    for part_name in ("encoder", "network", "decoder"):
        weights = getattr(grads.network, part_name).layers[0].weight
        assert np.any(np.asarray(weights) != 0.0), part_name


def test_time_is_an_input_of_the_right_hand_side_if_asked(
    small_config: DataConfig, small_panel: Panel, tmp_path: Path
) -> None:
    file = write_network(tmp_path, SOURCE, time_input="false")
    without = build(small_config, read_learning_config(file), small_panel, "latent_ode")
    n_latent = read_learning_config(file).network.latent_size
    assert without.network.network.layers[0].in_features == n_latent + len(small_panel.x_names)
    curves = without.network.predict(jnp.asarray(small_panel.times), jnp.asarray(small_panel.x[:2]))
    assert np.all(np.isfinite(curves))


def test_latent_size_must_be_at_least_one(latent_network: Path, tmp_path: Path) -> None:
    content = re.sub(r"^latent_size = .*$", "latent_size = 0", latent_network.read_text(), flags=re.MULTILINE)
    path = tmp_path / "invalid.toml"
    path.write_text(content)
    with pytest.raises(ConfigError, match="latent_size must be at least 1"):
        read_learning_config(path)


def test_latent_run(small_config: DataConfig, latent_learning: LearningConfig, runs: Path) -> None:
    """Training, saving, loading and evaluating a run: the files, the folder and the accuracy."""
    run = train(small_config, latent_learning, variant="latent_ode")
    assert run.parent == runs / small_config.name / latent_learning.name / "latent_ode"
    record = json.loads((run / "run.json").read_text())
    assert record["variant"] == "latent_ode" and "output" not in record
    assert {path.name for path in run.iterdir()} >= {"weights.eqx", "log.csv", "metrics.json", "learning.png"}
    metrics = json.loads((run / "metrics.json").read_text())
    for name in ("C", "E"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.9, name
    assert isinstance(load(run)[3], LatentODESurrogate)
    (run / "metrics.json").unlink()
    assert diagnose(run) == metrics
    # the three horizons run one after the other and the last ends with L-BFGS on the whole curve
    steps = [int(line.split(",")[0]) for line in (run / "log.csv").read_text().splitlines()[1:]]
    assert steps == sorted(steps) and steps[-1] == latent_learning.training.adam_steps + 30
    assert (run / "log.csv").read_text().splitlines()[-1].split(",")[1] == "lbfgs"


def test_command_line(
    small_data: Path, latent_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["train", str(small_data), str(latent_network), "--variant", "latent_ode"])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "mlp_32x2_nll" / "latent_ode").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out
