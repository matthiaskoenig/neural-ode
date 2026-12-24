"""The initial value of D and E, and what their right-hand side sees.

The initial value of a trajectory is known (02-model_setup.md 1.2): an observable whose initial value
varies reads it from the inputs, the others have one reference value, which is the exact initial value of
the simulation where the whole vector is observed and the mean of the measurements where it is projected
(03-model_data.md 1.3.1). The right-hand side sees the state and the varying parameters, not the initial
value. What decides is `SyntheticData`, never the variant.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from hybridode.data.config import DataConfig, with_vary_parameters
from hybridode.data.dataset import SyntheticData, generate_data
from hybridode.setup.blocks.initial import field_columns, initial_columns
from hybridode.setup.config import LearningConfig
from hybridode.setup.variants import build
from hybridode.tuning.fit import is_trainable
from hybridode.tuning.objective import START_WEIGHT, objective
from hybridode.tuning.train import _weights


@pytest.fixture(scope="module")
def varying_config(small_config: DataConfig) -> DataConfig:
    """Absorption with the five parameters as inputs of every trajectory, after the dose."""
    return with_vary_parameters(small_config, True)


@pytest.fixture(scope="module")
def varying_synthetic(varying_config: DataConfig) -> SyntheticData:
    return generate_data(varying_config)


@pytest.fixture(scope="module")
def varying_lotka_config(lotka_config: DataConfig) -> DataConfig:
    """Lotka-Volterra with the four rates as inputs of every trajectory, after the initial values."""
    return with_vary_parameters(lotka_config, True)


@pytest.fixture(scope="module")
def varying_lotka_synthetic(varying_lotka_config: DataConfig) -> SyntheticData:
    return generate_data(varying_lotka_config)


@pytest.fixture(scope="module")
def projected_config(varying_config: DataConfig) -> DataConfig:
    """Absorption without the absorption compartment: the dose is an input which is not an observable."""
    return dataclasses.replace(varying_config, observed="projected")


@pytest.fixture(scope="module")
def projected_synthetic(projected_config: DataConfig) -> SyntheticData:
    return generate_data(projected_config)


def test_the_columns_of_the_initial_values_and_of_the_vector_field(
    varying_synthetic: SyntheticData,
    projected_synthetic: SyntheticData,
    varying_lotka_synthetic: SyntheticData,
) -> None:
    # absorption, the whole vector: the dose `Agut` is an observable, so it is the start and no input of f
    assert varying_synthetic.y_names == ("Agut", "C", "Aelim", "E")
    assert initial_columns(varying_synthetic) == (0, -1, -1, -1)
    assert field_columns(varying_synthetic) == (1, 2, 3, 4, 5)
    # the projection leaves out `Agut`: no observable starts at an input, and the dose enters f
    assert initial_columns(projected_synthetic) == (-1, -1, -1)
    assert field_columns(projected_synthetic) == (0, 1, 2, 3, 4, 5)
    # Lotka-Volterra: both initial values are observables, the four rates are the inputs of f
    assert initial_columns(varying_lotka_synthetic) == (0, 1)
    assert field_columns(varying_lotka_synthetic) == (2, 3, 4, 5)


@pytest.mark.parametrize("variant", ["d_neural_ode", "e_latent_ode"])
def test_the_vector_field_does_not_take_the_initial_value_as_input(
    variant: str, varying_config: DataConfig, small_learning: LearningConfig, varying_synthetic: SyntheticData
) -> None:
    network = build(varying_config, small_learning, varying_synthetic, variant).predictor
    x = jnp.asarray(varying_synthetic.x[:2])
    # two trajectories which differ in the dose only: the inputs of the right-hand side are the same
    other = x.at[:, 0].set(x[:, 0] * 3.0)
    np.testing.assert_array_equal(jax.vmap(network.field_inputs)(x), jax.vmap(network.field_inputs)(other))
    assert jax.vmap(network.field_inputs)(x).shape == (2, 5)
    n_state = (
        len(varying_synthetic.y_names) if variant == "d_neural_ode" else small_learning.network.latent_size
    )
    assert network.network.layers[0].in_features == n_state + 5


@pytest.mark.parametrize("variant", ["d_neural_ode", "e_latent_ode"])
def test_a_masked_initial_value_enters_the_vector_field(
    variant: str,
    projected_config: DataConfig,
    small_learning: LearningConfig,
    projected_synthetic: SyntheticData,
) -> None:
    """The dose of the projection is no observable, so nothing else tells the ODE about it."""
    network = build(projected_config, small_learning, projected_synthetic, variant).predictor
    x = jnp.asarray(projected_synthetic.x[:2])
    other = x.at[:, 0].set(x[:, 0] * 3.0)
    assert not np.allclose(jax.vmap(network.field_inputs)(x), jax.vmap(network.field_inputs)(other))
    assert jax.vmap(network.field_inputs)(x).shape == (2, 6)


def test_the_exact_initial_value_of_the_whole_vector_is_the_start_of_d(
    small_config: DataConfig, small_learning: LearningConfig, small_synthetic: SyntheticData
) -> None:
    """The data are noisy, but the start is the exact initial value: the dose, and zero for the rest."""
    assert small_config.regime == "noisy" and not np.array_equal(small_synthetic.y, small_synthetic.y_clean)
    network = build(small_config, small_learning, small_synthetic, "d_neural_ode").predictor
    x = jnp.asarray(small_synthetic.x[:6])
    start = np.asarray(network.predict(jnp.asarray(small_synthetic.times[:1]), x))[:, 0, :]
    np.testing.assert_allclose(start, small_synthetic.u0[:6], rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(start[:, 0], small_synthetic.x[:6, 0], rtol=1e-5)
    assert not start[:, 1:].any() or np.abs(start[:, 1:]).max() < 1e-9
    assert not is_trainable(network.initial)


def test_a_projected_start_is_the_mean_of_the_measurements_and_the_known_initial_value_where_there_is_one(
    projected_config: DataConfig, small_learning: LearningConfig, projected_synthetic: SyntheticData
) -> None:
    network = build(projected_config, small_learning, projected_synthetic, "d_neural_ode").predictor
    train = projected_synthetic.subset("train")
    first = np.nanmean(np.where(train.mask[:, 0], train.y[:, 0], np.nan), axis=0)
    start = np.asarray(
        network.predict(jnp.asarray(projected_synthetic.times[:1]), jnp.asarray(projected_synthetic.x[:6]))
    )
    np.testing.assert_allclose(start[:, 0, :], np.broadcast_to(first, (6, len(first))), rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("variant", ["d_neural_ode", "e_latent_ode"])
def test_two_trajectories_with_different_initial_values_start_at_different_points(
    lotka_config: DataConfig, small_learning: LearningConfig, lotka_synthetic: SyntheticData, variant: str
) -> None:
    network = build(lotka_config, small_learning, lotka_synthetic, variant).predictor
    x = jnp.asarray(lotka_synthetic.x[:2])
    assert not np.allclose(x[0, :2], x[1, :2])
    start = np.asarray(network.predict(jnp.asarray(lotka_synthetic.times[:1]), x))[:, 0, :]
    if variant == "d_neural_ode":
        # the ODE starts exactly at the initial values of the trajectory
        np.testing.assert_allclose(start, np.asarray(x[:, :2]), rtol=1e-5)
    assert not np.allclose(start[0], start[1])


def test_the_latent_start_has_an_encoder_only_where_an_initial_value_varies(
    small_config: DataConfig,
    small_learning: LearningConfig,
    small_synthetic: SyntheticData,
    projected_config: DataConfig,
    projected_synthetic: SyntheticData,
) -> None:
    # the dose is an observable which varies: the encoder reads the inputs
    read = build(small_config, small_learning, small_synthetic, "e_latent_ode").predictor
    assert read.z0 is None and is_trainable(read.encoder.layers[0].weight)
    starts = jax.vmap(read.latent_start)(jnp.asarray(small_synthetic.x[:6]))
    assert starts.shape == (6, small_learning.network.latent_size)
    assert float(jnp.abs(starts - starts[0]).max()) > 0.0
    # the projection: every observable starts at one value, so one trained vector is the start of all
    plain = build(projected_config, small_learning, projected_synthetic, "e_latent_ode").predictor
    assert plain.encoder is None
    assert is_trainable(plain.z0) and plain.z0.shape == (small_learning.network.latent_size,)
    starts = jax.vmap(plain.latent_start)(jnp.asarray(projected_synthetic.x[:6]))
    np.testing.assert_allclose(np.asarray(starts), np.asarray(starts[:1]).repeat(6, axis=0))


def test_the_encoder_costs_parameters_which_the_shared_start_does_not_have(
    small_config: DataConfig,
    small_learning: LearningConfig,
    small_synthetic: SyntheticData,
    projected_config: DataConfig,
    projected_synthetic: SyntheticData,
) -> None:
    def count(tree: object) -> int:
        return sum(leaf.size for leaf in jax.tree.leaves(eqx.filter(tree, is_trainable)))

    n_latent = small_learning.network.latent_size
    shared = build(projected_config, small_learning, projected_synthetic, "e_latent_ode").predictor
    assert count(shared) == n_latent + count(shared.network) + count(shared.decoder)
    encoded = build(small_config, small_learning, small_synthetic, "e_latent_ode").predictor
    assert count(encoded) == count(encoded.encoder) + count(encoded.network) + count(encoded.decoder)


def test_the_residual_holds_the_decoded_start_at_the_initial_value(
    small_learning: LearningConfig, projected_config: DataConfig, projected_synthetic: SyntheticData
) -> None:
    """Without an encoder the one trained start `z0` is held at the common initial value by a residual."""
    model = build(projected_config, small_learning, projected_synthetic, "e_latent_ode")
    assert model.predictor.encoder is None
    synthetic = projected_synthetic
    x = jnp.asarray(synthetic.subset("train").x)
    before = float(model.predictor.start_error(x))
    assert np.isfinite(before) and before > 0
    # it is a loss term: the objective has it, with its weight, and without it when it is switched off
    args = (
        jnp.asarray(synthetic.times),
        x,
        jnp.asarray(synthetic.subset("train").y),
        jnp.asarray(synthetic.subset("train").mask),
    )
    with_start, without = objective(model, *args, start=True), objective(model, *args, start=False)
    assert float(with_start - without) == pytest.approx(START_WEIGHT * before, rel=1e-4)
    # the gradient of the residual reaches the decoder and the start, and minimizing it holds the start
    params, static = eqx.partition(model.predictor, is_trainable)
    optimizer = optax.adam(1e-2)
    state = optimizer.init(params)

    @jax.jit
    def step(params, state):
        grads = jax.grad(lambda p: eqx.combine(p, static).start_error(x))(params)
        updates, state = optimizer.update(grads, state)
        return optax.apply_updates(params, updates), state

    for _ in range(300):
        params, state = step(params, state)
    after = eqx.combine(params, static)
    assert float(after.start_error(x)) < before / 10


@pytest.mark.parametrize("case", ["small", "lotka"])
def test_with_an_encoder_there_is_no_start_residual(
    case: str,
    small_config: DataConfig,
    small_learning: LearningConfig,
    small_synthetic: SyntheticData,
    lotka_config: DataConfig,
    lotka_synthetic: SyntheticData,
) -> None:
    """An encoder sets the start of each patient from its initial value: the penalty is switched off."""
    config, synthetic = {"small": (small_config, small_synthetic), "lotka": (lotka_config, lotka_synthetic)}[
        case
    ]
    model = build(config, small_learning, synthetic, "e_latent_ode")
    assert model.predictor.encoder is not None
    train = synthetic.subset("train")
    x = jnp.asarray(train.x)
    assert float(model.predictor.start_error(x)) == 0.0
    args = (jnp.asarray(synthetic.times), x, jnp.asarray(train.y), jnp.asarray(train.mask))
    assert float(objective(model, *args, start=True)) == float(objective(model, *args, start=False))


def test_the_weights_of_the_loss_are_one_per_measured_observable(
    projected_config: DataConfig, small_learning: LearningConfig
) -> None:
    """In a projection the file has more observables than the data have columns: weights follow the data."""
    assert len(projected_config.observables) > len(projected_config.measured_names)
    training = dataclasses.replace(small_learning.training, weights={"C": 2.0, "Agut": 5.0})
    weights = _weights(projected_config, dataclasses.replace(small_learning, training=training))
    names = projected_config.measured_names
    assert weights.shape == (len(names),)
    # `Agut` is an observable of the file which is not measured: its weight is of no column
    np.testing.assert_array_equal(np.asarray(weights), [2.0 if name == "C" else 1.0 for name in names])
