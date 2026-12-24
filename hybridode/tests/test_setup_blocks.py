"""The building blocks of `setup/`: the multilayer perceptron and the scaling."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import Numerics
from hybridode.data.dataset import SyntheticData
from hybridode.setup.blocks.mlp import ACTIVATIONS, mlp
from hybridode.setup.blocks.scaling import Scaler
from hybridode.setup.config import NetworkConfig
from hybridode.setup.variants.b_simple_nn import SimpleNN
from hybridode.setup.variants.c_spline import Spline
from hybridode.setup.variants.d_neural_ode import NeuralODE
from hybridode.setup.variants.e_latent_ode import LatentODE
from hybridode.tuning.fit import is_trainable


@pytest.mark.parametrize("activation", sorted(ACTIVATIONS))
def test_mlp(activation: str) -> None:
    network = mlp(3, 2, width=8, depth=2, activation=activation, key=jax.random.PRNGKey(0))
    y = network(jnp.asarray([0.1, -0.2, 0.3]))
    assert y.shape == (2,) and y.dtype == jnp.float64
    assert len(network.layers) == 3


def test_zero_last_layer() -> None:
    """A network with a zero last layer gives zero for every input, but can be trained."""
    network = mlp(3, 2, width=8, depth=2, activation="tanh", key=jax.random.PRNGKey(0), zero_last=True)
    x = jnp.asarray([0.5, -1.0, 2.0])
    np.testing.assert_array_equal(network(x), np.zeros(2))
    grad = eqx.filter_grad(lambda n: jnp.sum(n(x)))(network)
    assert jnp.any(grad.layers[-1].weight != 0)


def test_scaler() -> None:
    rng = np.random.default_rng(0)
    values = np.stack(
        [rng.normal(5.0, 2.0, 500), np.exp(rng.normal(1.0, 0.5, 500)), np.full(500, 3.0)], axis=1
    )
    scaler = Scaler.fit(values, (False, True, False))
    scaled = np.asarray(jax.vmap(scaler)(jnp.asarray(values)))
    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), [1.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(jax.vmap(scaler.inverse)(jnp.asarray(scaled)), values, rtol=1e-12)
    with pytest.raises(ValueError, match="not positive"):
        Scaler.fit(np.asarray([[1.0], [-1.0]]), (True,))


def test_scaler_has_finite_gradients() -> None:
    scaler = Scaler.fit(np.asarray([[1.0, -2.0], [3.0, 5.0]]), (True, False))
    grad = jax.jacobian(scaler)(jnp.asarray([2.0, -1.0]))
    assert jnp.all(jnp.isfinite(grad))


def test_scaling_is_fitted_on_the_training_part_only(small_synthetic: SyntheticData) -> None:
    """The validation and the test patients take no part in the scaling or the initial value of a network."""
    config = NetworkConfig(width=8, depth=2, activation="tanh")
    rows = small_synthetic.split != "train"
    assert rows.any() and not rows.all()
    # other values for the patients of the other parts: the inputs, the measurements, all of them
    changed = dataclasses.replace(
        small_synthetic,
        x=np.where(rows[:, None], small_synthetic.x * 3.0, small_synthetic.x),
        y=np.where(rows[:, None, None], small_synthetic.y * 7.0 + 5.0, small_synthetic.y),
    )
    key = jax.random.PRNGKey(0)
    for create in (
        lambda synthetic: SimpleNN.create(synthetic, config, key),
        lambda synthetic: Spline.create(synthetic, config, key),
        lambda synthetic: NeuralODE.create(synthetic, config, key, Numerics()),
        lambda synthetic: LatentODE.create(synthetic, config, key, Numerics()),
    ):
        before, after = create(small_synthetic), create(changed)
        for scaler in ("scale_in", "scale_out"):
            np.testing.assert_array_equal(getattr(before, scaler).shift, getattr(after, scaler).shift)
            np.testing.assert_array_equal(getattr(before, scaler).scale, getattr(after, scaler).scale)
    np.testing.assert_array_equal(
        NeuralODE.create(small_synthetic, config, key, Numerics()).initial,
        NeuralODE.create(changed, config, key, Numerics()).initial,
    )


def test_scaling_is_not_trained(small_synthetic: SyntheticData) -> None:
    network = SimpleNN.create(
        small_synthetic, NetworkConfig(width=8, depth=2, activation="tanh"), jax.random.PRNGKey(0)
    )
    params, static = eqx.partition(network, is_trainable)
    assert params.scale_in.shift is None and params.scale_out.scale is None and params.time_step is None
    assert static.network.layers[0].weight is None
    assert params.network.layers[0].weight is not None
