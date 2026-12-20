"""The network of the SimpleNN-Surrogate."""

import dataclasses
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import ConfigError, Numerics
from hybridode.data.dataset import Panel
from hybridode.setup.config import NetworkConfig
from hybridode.setup.nn.latent_ode import DECODER_SCALE, LatentODE
from hybridode.setup.nn.neural_ode import NeuralODE
from hybridode.setup.nn.simple_nn import SimpleNN
from hybridode.tuning.fit import is_trainable


def test_simple_nn(small_panel: Panel) -> None:
    network = SimpleNN.create(
        small_panel, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0)
    )
    times, x = jnp.asarray(small_panel.times), jnp.asarray(small_panel.x[:5])
    prediction = network.predict(times, x)
    assert prediction.shape == (5, len(times), len(small_panel.y_names))
    np.testing.assert_allclose(prediction[3, 4], network(times[4], x[3]), rtol=1e-12)
    # scaled to the training patients: the scaled inputs are standardized
    train = small_panel.subset("train")
    assert network.time_step == 5.0
    np.testing.assert_allclose(network.scale_in.shift[2:], np.log(train.x).mean(axis=0), rtol=1e-12)
    measured = np.where(train.mask, train.y, np.nan)
    np.testing.assert_allclose(network.scale_out.shift, np.nanmean(measured, axis=(0, 1)), rtol=1e-12)
    np.testing.assert_allclose(network.scale_out.scale, np.nanstd(measured, axis=(0, 1)), rtol=1e-12)


def test_scaling_is_fitted_on_the_training_part_only(small_panel: Panel) -> None:
    """The validation and the test patients take no part in the scaling or the initial value of a network."""
    config = NetworkConfig(width=8, depth=2, activation="tanh")
    rows = small_panel.split != "train"
    assert rows.any() and not rows.all()
    # other values for the patients of the other parts: the inputs, the measurements, all of them
    changed = dataclasses.replace(
        small_panel,
        x=np.where(rows[:, None], small_panel.x * 3.0, small_panel.x),
        y=np.where(rows[:, None, None], small_panel.y * 7.0 + 5.0, small_panel.y),
    )
    key = jax.random.PRNGKey(0)
    for create in (
        lambda panel: SimpleNN.create(panel, config, key),
        lambda panel: NeuralODE.create(panel, config, key, Numerics()),
        lambda panel: LatentODE.create(panel, config, key, Numerics()),
    ):
        before, after = create(small_panel), create(changed)
        for scaler in ("scale_in", "scale_out"):
            np.testing.assert_array_equal(getattr(before, scaler).shift, getattr(after, scaler).shift)
            np.testing.assert_array_equal(getattr(before, scaler).scale, getattr(after, scaler).scale)
    np.testing.assert_array_equal(
        NeuralODE.create(small_panel, config, key, Numerics()).initial,
        NeuralODE.create(changed, config, key, Numerics()).initial,
    )


def test_scaling_is_not_trained(small_panel: Panel) -> None:
    network = SimpleNN.create(
        small_panel, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0)
    )
    params, static = eqx.partition(network, is_trainable)
    assert params.scale_in.shift is None and params.scale_out.scale is None and params.time_step is None
    assert static.network.layers[0].weight is None
    assert params.network.layers[0].weight is not None


def test_grid_network(small_panel: Panel) -> None:
    """The `grid` form: the whole curve of a patient at once, with the same hidden layers."""
    config = NetworkConfig(width=8, depth=2, activation="tanh")
    network = SimpleNN.create(small_panel, config, jax.random.PRNGKey(0), "grid")
    pointwise = SimpleNN.create(small_panel, config, jax.random.PRNGKey(0))
    times, x = jnp.asarray(small_panel.times), jnp.asarray(small_panel.x[:5])
    assert network.output == "grid" and pointwise.output == "pointwise"
    prediction = network.predict(times, x)
    assert prediction.shape == (5, len(times), len(small_panel.y_names))
    np.testing.assert_allclose(jax.jit(lambda t, x: network.predict(t, x))(times, x), prediction, rtol=1e-12)
    # only the first and the last layer differ
    assert network.network.layers[0].weight.shape == (8, small_panel.x.shape[1])
    assert network.network.layers[-1].weight.shape == (len(times) * len(small_panel.y_names), 8)
    assert network.network.layers[1].weight.shape == pointwise.network.layers[1].weight.shape
    # scaled per observable over all times, as in the pointwise form
    np.testing.assert_allclose(network.scale_out.shift, pointwise.scale_out.shift, rtol=1e-12)
    np.testing.assert_allclose(network.scale_out.scale, pointwise.scale_out.scale, rtol=1e-12)
    train = small_panel.subset("train")
    np.testing.assert_allclose(network.scale_in.shift, np.log(train.x).mean(axis=0), rtol=1e-12)


@pytest.mark.parametrize("jit", [False, True])
def test_grid_network_rejects_another_grid(small_panel: Panel, jit: bool) -> None:
    network = SimpleNN.create(
        small_panel, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0), "grid"
    )
    predict = jax.jit(lambda t, x: network.predict(t, x)) if jit else network.predict
    times, x = jnp.asarray(small_panel.times), jnp.asarray(small_panel.x[:2])
    with pytest.raises(ValueError, match="time grid"):
        predict(jnp.linspace(times[0], times[-1], 201), x)
    # the same number of times, other values
    with pytest.raises(Exception, match="time grid"):
        jax.block_until_ready(predict(times + 1.0, x))


def test_unknown_output_form(small_panel: Panel) -> None:
    with pytest.raises(ConfigError, match="output must be one of"):
        SimpleNN.create(
            small_panel, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0), "curve"
        )


def test_spline_network(small_panel: Panel) -> None:
    """The `grid_interpol` form: coefficients of cubic B-splines, any time within the data."""
    config = NetworkConfig(width=8, depth=2, activation="tanh", basis_functions=6)
    network = SimpleNN.create(small_panel, config, jax.random.PRNGKey(0), "grid_interpol")
    assert network.output == "grid_interpol"
    assert network.network.layers[-1].weight.shape == (6 * len(small_panel.y_names), 8)
    times, x = jnp.linspace(0.0, 240.0, 977), jnp.asarray(small_panel.x[:3])
    basis = network.basis_values(times)
    assert basis.shape == (977, 6) and np.all(basis >= 0)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, rtol=1e-12)
    prediction = jax.jit(lambda t, x: network.predict(t, x))(times, x)
    assert prediction.shape == (3, 977, len(small_panel.y_names))
    # smooth: the curve is the same at a time, whatever the other times are
    np.testing.assert_allclose(network.predict(times[100:103], x), prediction[:, 100:103], rtol=1e-12)
    # a single coefficient vector per patient and observable gives the whole curve
    coefficients = network.network(network.scale_in(x[1])).reshape(6, len(small_panel.y_names))
    np.testing.assert_allclose(prediction[1], network.scale_out.inverse(basis @ coefficients), rtol=1e-12)


@pytest.mark.parametrize("jit", [False, True])
def test_spline_network_rejects_times_outside(small_panel: Panel, jit: bool) -> None:
    network = SimpleNN.create(
        small_panel,
        NetworkConfig(width=8, depth=2, activation="tanh"),
        jax.random.PRNGKey(0),
        "grid_interpol",
    )
    predict = jax.jit(lambda t, x: network.predict(t, x)) if jit else network.predict
    with pytest.raises(Exception, match="only times from 0 to 240"):
        jax.block_until_ready(predict(jnp.asarray([0.0, 241.0]), jnp.asarray(small_panel.x[:2])))


def test_output_scale(small_panel: Panel) -> None:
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
        scaled, unscaled = pick(create(small_panel, small, key)), pick(create(small_panel, plain, key))
        # the decoder of the LatentODE starts at DECODER_SCALE, the scale replaces it
        start = DECODER_SCALE if create.func == LatentODE.create else 1.0
        np.testing.assert_allclose(last(unscaled) * 0.1 / start, last(scaled), rtol=1e-6)
