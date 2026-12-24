"""The LatentODE-Proxy (variant E): the networks, the initial value, runs and files.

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
from hybridode.data.dataset import SyntheticData
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.setup.io.load import load
from hybridode.setup.variants import build
from hybridode.setup.variants.base import TrainedModel
from hybridode.setup.variants.e_latent_ode import DECODER_SCALE
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.fit import is_trainable
from hybridode.tuning.objective import objective
from hybridode.tuning.train import train

from .conftest import write_network

SOURCE = "network.toml"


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
    small_config: DataConfig, latent_learning: LearningConfig, small_synthetic: SyntheticData
) -> TrainedModel:
    return build(small_config, latent_learning, small_synthetic, "e_latent_ode")


def test_the_variant_chooses_the_model_not_the_network_file(
    small_config: DataConfig, small_learning: LearningConfig, small_synthetic: SyntheticData
) -> None:
    """One network file serves every variant, and the hidden layers are the same in all of them."""
    latent = build(small_config, small_learning, small_synthetic, "e_latent_ode")
    ode = build(small_config, small_learning, small_synthetic, "d_neural_ode")
    assert isinstance(latent, TrainedModel) and latent.predictor.output == "e_latent_ode"
    assert isinstance(ode, TrainedModel)
    hidden = [layer.out_features for layer in ode.predictor.network.layers[:-1]]
    for part in (latent.predictor.network, latent.predictor.decoder):
        assert [layer.out_features for layer in part.layers[:-1]] == hidden


def test_the_latent_size_shapes_the_networks(
    latent_model: TrainedModel, latent_learning: LearningConfig, small_synthetic: SyntheticData
) -> None:
    """The initial value varies: an encoder sets the start, the field gives its derivative."""
    network = latent_model.predictor
    n_latent = latent_learning.network.latent_size
    n_inputs, n_observables = len(small_synthetic.x_names), len(small_synthetic.y_names)
    n_field = len(small_synthetic.parameter_names)
    assert network.z0 is None and network.encoder.layers[0].in_features == n_inputs
    assert network.encoder.layers[-1].out_features == n_latent
    assert network.network.layers[0].in_features == n_latent + n_field
    assert network.network.layers[-1].out_features == n_latent
    assert network.decoder.layers[0].in_features == n_latent
    assert network.decoder.layers[-1].out_features == n_observables


def test_the_decoder_starts_small_so_the_first_curves_are_flat(
    latent_model: TrainedModel, small_synthetic: SyntheticData
) -> None:
    """Small, not zero: a zero last layer would cut the gradient to the encoder and the field."""
    last = latent_model.predictor.decoder.layers[-1]
    assert np.all(last.weight != 0.0)
    assert np.abs(np.asarray(last.weight)).max() < DECODER_SCALE
    curves = latent_model.predictor.predict(
        jnp.asarray(small_synthetic.times), jnp.asarray(small_synthetic.x[:4])
    )
    scale = np.asarray(latent_model.predictor.scale_out.scale)
    shift = np.asarray(latent_model.predictor.scale_out.shift)
    # the untrained curves stay within a tenth of a standard deviation of the mean of the measurements
    assert np.abs((np.asarray(curves) - shift) / scale).max() < 0.1


def test_prediction_for_times_in_any_order(
    latent_model: TrainedModel, small_synthetic: SyntheticData
) -> None:
    times, x = jnp.asarray(small_synthetic.times), jnp.asarray(small_synthetic.x[:3])
    order = np.random.default_rng(0).permutation(len(times))
    shuffled = latent_model.predictor.predict(times[order], x)
    expected = latent_model.predictor.predict(times, x)[:, order]
    np.testing.assert_allclose(shuffled, expected, rtol=1e-6, atol=1e-9)


def test_time_before_the_first_sampling_time_is_an_error(
    latent_model: TrainedModel, small_synthetic: SyntheticData
) -> None:
    with pytest.raises(Exception, match="predicts only times"):
        latent_model.predictor.predict(jnp.asarray([-1.0, 5.0]), jnp.asarray(small_synthetic.x[:2]))


def test_the_gradient_reaches_the_start_the_field_and_the_decoder(
    latent_model: TrainedModel, small_synthetic: SyntheticData
) -> None:
    """The point of the small, non-zero decoder: the start and the field are trained from the first step."""
    part = small_synthetic.subset("train")
    args = (jnp.asarray(small_synthetic.times), jnp.asarray(part.x[:8]), jnp.asarray(part.y[:8]))
    grads = eqx.filter_grad(lambda m: objective(m, *args, jnp.asarray(part.mask[:8])))(latent_model)
    leaves = jax.tree.leaves(eqx.filter(grads, is_trainable))
    assert leaves and all(np.all(np.isfinite(leaf)) for leaf in leaves)
    for part_name in ("network", "decoder", "encoder"):
        weights = getattr(grads.predictor, part_name).layers[0].weight
        assert np.any(np.asarray(weights) != 0.0), part_name


def test_the_right_hand_side_of_the_latent_state_is_autonomous(
    latent_model: TrainedModel, latent_learning: LearningConfig, small_synthetic: SyntheticData
) -> None:
    network = latent_model.predictor
    n_latent, n_field = latent_learning.network.latent_size, len(small_synthetic.parameter_names)
    assert network.network.layers[0].in_features == n_latent + n_field
    state, scaled_x = jnp.linspace(-1.0, 1.0, n_latent), jnp.linspace(0.5, -0.5, n_field)
    early, late = (network._field(jnp.asarray(t), state, scaled_x) for t in (0.0, 0.9))
    np.testing.assert_array_equal(early, late)
    assert not hasattr(network, "time_input")


def test_latent_size_must_be_at_least_one(latent_network: Path, tmp_path: Path) -> None:
    content = re.sub(r"^latent_size = .*$", "latent_size = 0", latent_network.read_text(), flags=re.MULTILINE)
    path = tmp_path / "invalid.toml"
    path.write_text(content)
    with pytest.raises(ConfigError, match="latent_size must be at least 1"):
        read_learning_config(path)


def test_latent_run(small_config: DataConfig, latent_learning: LearningConfig, runs: Path) -> None:
    """Training, saving, loading and evaluating a run: the files, the folder and the accuracy."""
    run = train(small_config, latent_learning, variant="e_latent_ode")
    assert run.parent == runs / small_config.name / latent_learning.name / "e_latent_ode"
    record = json.loads((run / "run.json").read_text())
    assert record["variant"] == "e_latent_ode" and "output" not in record
    assert {path.name for path in run.iterdir()} >= {"weights.eqx", "log.csv", "metrics.json", "learning.png"}
    metrics = json.loads((run / "metrics.json").read_text())
    # the initial value and five parameters vary: held-out patients are predicted roughly
    for name in ("C", "E"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.6, name
    assert isinstance(load(run)[3], TrainedModel)
    (run / "metrics.json").unlink()
    assert diagnose(run) == metrics
    # the three horizons run one after the other and the last ends with L-BFGS on the whole curve
    steps = [int(line.split(",")[0]) for line in (run / "log.csv").read_text().splitlines()[1:]]
    assert steps == sorted(steps) and steps[-1] == latent_learning.training.adam_steps + 30
    assert (run / "log.csv").read_text().splitlines()[-1].split(",")[1] == "lbfgs"


def test_command_line(
    small_data: Path, latent_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["train", str(small_data), str(latent_network), "--variant", "e_latent_ode"])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "network" / "e_latent_ode").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out
