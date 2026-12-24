"""The base of the predictors and the variants B (SimpleNN) and C (spline)."""

import dataclasses
import json
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import DataConfig, Numerics
from hybridode.data.dataset import SyntheticData
from hybridode.data.io import dataset
from hybridode.evaluation.evaluate import evaluate
from hybridode.setup.config import LearningConfig, NetworkConfig, read_learning_config, training_seed
from hybridode.setup.io.load import load
from hybridode.setup.variants.b_simple_nn import SimpleNN, build
from hybridode.setup.variants.c_spline import Spline
from hybridode.setup.variants.d_neural_ode import NeuralODE
from hybridode.setup.variants.e_latent_ode import DECODER_SCALE, LatentODE
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.train import train


def test_simple_nn(small_synthetic: SyntheticData) -> None:
    network = SimpleNN.create(
        small_synthetic, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0)
    )
    times, x = jnp.asarray(small_synthetic.times), jnp.asarray(small_synthetic.x[:5])
    prediction = network.predict(times, x)
    assert prediction.shape == (5, len(times), len(small_synthetic.y_names))
    np.testing.assert_allclose(prediction[3, 4], network(times[4], x[3]), rtol=1e-12)
    # scaled to the training patients: the scaled inputs are standardized
    train = small_synthetic.subset("train")
    assert network.time_step == 5.0
    expected = np.where(small_synthetic.log_x, np.log(train.x), train.x).mean(axis=0)
    np.testing.assert_allclose(network.scale_in.shift[2:], expected, rtol=1e-12)
    measured = np.where(train.mask, train.y, np.nan)
    np.testing.assert_allclose(network.scale_out.shift, np.nanmean(measured, axis=(0, 1)), rtol=1e-12)
    np.testing.assert_allclose(network.scale_out.scale, np.nanstd(measured, axis=(0, 1)), rtol=1e-12)


def test_every_predictor_answers_start_error_and_it_is_zero_with_an_encoder(
    small_synthetic: SyntheticData,
) -> None:
    """The loss asks every predictor alike; E has a residual only with the one trained start `z0`."""
    config = NetworkConfig(width=8, depth=2, activation="tanh")
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(small_synthetic.x[:4])
    for network in (
        SimpleNN.create(small_synthetic, config, key),
        Spline.create(small_synthetic, config, key),
        NeuralODE.create(small_synthetic, config, key, Numerics()),
        LatentODE.create(small_synthetic, config, key, Numerics()),  # the encoder sets the start
    ):
        assert float(network.start_error(x)) == 0.0


def test_spline_network(small_synthetic: SyntheticData) -> None:
    """Variant C: coefficients of cubic B-splines, any time within the data."""
    config = NetworkConfig(width=8, depth=2, activation="tanh", basis_functions=6)
    network = Spline.create(small_synthetic, config, jax.random.PRNGKey(0))
    assert network.output == "c_spline"
    assert network.network.layers[-1].weight.shape == (6 * len(small_synthetic.y_names), 8)
    times, x = jnp.linspace(0.0, 240.0, 977), jnp.asarray(small_synthetic.x[:3])
    basis = network.basis_values(times)
    assert basis.shape == (977, 6) and np.all(basis >= 0)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, rtol=1e-12)
    prediction = jax.jit(lambda t, x: network.predict(t, x))(times, x)
    assert prediction.shape == (3, 977, len(small_synthetic.y_names))
    # smooth: the curve is the same at a time, whatever the other times are
    np.testing.assert_allclose(network.predict(times[100:103], x), prediction[:, 100:103], rtol=1e-12)
    # a single coefficient vector per patient and observable gives the whole curve
    coefficients = network.network(network.scale_in(x[1])).reshape(6, len(small_synthetic.y_names))
    np.testing.assert_allclose(prediction[1], network.scale_out.inverse(basis @ coefficients), rtol=1e-12)


@pytest.mark.parametrize("jit", [False, True])
def test_spline_network_rejects_times_outside(small_synthetic: SyntheticData, jit: bool) -> None:
    network = Spline.create(
        small_synthetic, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0)
    )
    predict = jax.jit(lambda t, x: network.predict(t, x)) if jit else network.predict
    with pytest.raises(Exception, match="only times from 0 to 240"):
        jax.block_until_ready(predict(jnp.asarray([0.0, 241.0]), jnp.asarray(small_synthetic.x[:2])))


def test_output_scale(small_synthetic: SyntheticData) -> None:
    """The scale of the last layer is a knob; without it every network keeps its own start."""
    key = jax.random.PRNGKey(0)
    plain = NetworkConfig(width=8, depth=2, activation="tanh")
    small = NetworkConfig(width=8, depth=2, activation="tanh", output_scale=0.1)

    def last(network: eqx.Module) -> np.ndarray:
        return np.asarray(network.layers[-1].weight)

    for create, pick in (
        (partial(SimpleNN.create), lambda n: n.network),
        (partial(NeuralODE.create, numerics=Numerics()), lambda n: n.network),
        (partial(LatentODE.create, numerics=Numerics()), lambda n: n.decoder),
    ):
        scaled, unscaled = (
            pick(create(small_synthetic, small, key)),
            pick(create(small_synthetic, plain, key)),
        )
        # the decoder of the LatentODE starts at DECODER_SCALE, the scale replaces it
        start = DECODER_SCALE if create.func == LatentODE.create else 1.0
        np.testing.assert_allclose(last(unscaled) * 0.1 / start, last(scaled), rtol=1e-6)


def test_the_logarithmic_time_of_b_counts_from_the_first_time(small_synthetic: SyntheticData) -> None:
    """`t_log = log(1 + (t - t0) / dt)` (02-model_setup.md 2.2): a shift of all times does not move it."""
    config = NetworkConfig(width=8, depth=2, activation="tanh")
    shifted_synthetic = dataclasses.replace(small_synthetic, times=small_synthetic.times + 100.0)
    base = SimpleNN.create(small_synthetic, config, jax.random.PRNGKey(0))
    shifted = SimpleNN.create(shifted_synthetic, config, jax.random.PRNGKey(0))
    # the feature is zero at the first time: its mean is that of the logarithm of the offsets from it
    expected = np.log1p((small_synthetic.times - small_synthetic.times[0]) / base.time_step)
    np.testing.assert_allclose(base.scale_in.shift[1], expected.mean(), rtol=1e-12)
    np.testing.assert_allclose(shifted.scale_in.shift[1], base.scale_in.shift[1], rtol=1e-12)
    np.testing.assert_allclose(shifted.scale_in.scale[1], base.scale_in.scale[1], rtol=1e-12)


def test_network_learns_the_synthetic(run: Path) -> None:
    """Validation patients, which the training has not seen, are predicted."""
    metrics = json.loads((run / "metrics.json").read_text())
    assert (metrics["train"]["n_subjects"], metrics["valid"]["n_subjects"]) == (28, 10)
    assert "test" not in metrics
    for part in ("train", "valid"):
        assert metrics[part]["split"] == part
        for name in ("C", "E"):
            # five parameters and the initial value vary: held-out patients are predicted roughly
            assert metrics[part]["observables"][name]["r2_truth"] > (0.9 if part == "train" else 0.6), (
                part,
                name,
            )
    assert set(metrics["error_model"]["C"]) == {
        "proportional",
        "proportional_data",
        "additive",
        "additive_data",
    }


def test_training_seed(small_config: DataConfig, small_learning: LearningConfig, tmp_path: Path) -> None:
    """A seed of the network file changes the initial weights, not the data."""
    path = Path(tmp_path) / "seeded.toml"
    path.write_text(small_learning.text + "\nseed = 7\n")
    seeded = read_learning_config(path)
    synthetic = dataset(small_config)
    first = build(small_config, small_learning, synthetic).predictor.network.layers[0].weight
    second = build(small_config, seeded, synthetic).predictor.network.layers[0].weight
    assert not np.allclose(first, second)
    assert training_seed(small_config, small_learning) == small_config.seed
    assert training_seed(small_config, seeded) == 7


def test_curve_run(small_config: DataConfig, small_learning: LearningConfig, runs: Path) -> None:
    """Training, saving, loading and evaluating a run of variant C, which gives a whole curve."""
    output = "c_spline"
    run = train(small_config, small_learning, variant=output)
    assert run.parent == runs / small_config.name / small_learning.name / output
    assert json.loads((run / "run.json").read_text())["variant"] == output
    metrics = json.loads((run / "metrics.json").read_text())
    for name in ("C", "E"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.6, name
    assert load(run)[3].predictor.output == output
    (run / "metrics.json").unlink()
    assert diagnose(run) == metrics
    assert evaluate(run)["n_subjects"] == 10
