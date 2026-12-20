"""The initial value of D and E: the mean of the training measurements, or the input vector.

The exception is a case whose input vector holds the initial value of an observable
(Lotka-Volterra). What decides is `initial_columns` of the data, never the variant.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from hybridode.data.config import DataConfig, initial_columns
from hybridode.data.dataset import Panel
from hybridode.setup.config import LearningConfig
from hybridode.setup.variants import build
from hybridode.tuning.fit import is_trainable
from hybridode.tuning.objective import START_WEIGHT, objective


def test_the_input_column_of_an_observable_comes_from_the_ids(
    small_config: DataConfig,
    small_panel: Panel,
    lotka_config: DataConfig,
    lotka_panel: Panel,
) -> None:
    assert initial_columns(("a", "b", "c"), ("c", "x", "a")) == (2, -1, 0)
    # absorption: the inputs are no observables, so there is no column
    assert small_config.initial_columns == small_panel.initial_columns == (-1,) * len(small_panel.y_names)
    # Lotka-Volterra: the dose target and the covariate are the two observables
    assert lotka_config.subject_inputs == ("y1", "y2") and lotka_config.observables.keys() == {"y1", "y2"}
    assert lotka_config.initial_columns == lotka_panel.initial_columns == (0, 1)


@pytest.mark.parametrize("variant", ["d_neural_ode", "e_latent_ode"])
def test_two_trajectories_with_different_initial_values_start_at_different_points(
    lotka_config: DataConfig, small_learning: LearningConfig, lotka_panel: Panel, variant: str
) -> None:
    network = build(lotka_config, small_learning, lotka_panel, variant).network
    x = jnp.asarray(lotka_panel.x[:2])
    assert not np.allclose(x[0], x[1])
    start = np.asarray(network.predict(jnp.asarray(lotka_panel.times[:1]), x))[:, 0, :]
    if variant == "d_neural_ode":
        # the ODE starts exactly at the input vector
        np.testing.assert_allclose(start, np.asarray(x), rtol=1e-5)
    assert not np.allclose(start[0], start[1])


def test_a_start_which_is_the_mean_of_the_measurements_stays_the_rule_on_absorption(
    small_config: DataConfig, small_learning: LearningConfig, small_panel: Panel
) -> None:
    network = build(small_config, small_learning, small_panel, "d_neural_ode").network
    train = small_panel.subset("train")
    first = np.nanmean(np.where(train.mask[:, 0], train.y[:, 0], np.nan), axis=0)
    start = np.asarray(network.predict(jnp.asarray(small_panel.times[:1]), jnp.asarray(small_panel.x[:6])))
    np.testing.assert_allclose(start[:, 0, :], np.broadcast_to(first, (6, len(first))), rtol=1e-5)
    assert not is_trainable(network.initial)


def test_the_latent_start_has_an_encoder_only_where_the_inputs_hold_the_initial_value(
    small_config: DataConfig,
    small_learning: LearningConfig,
    small_panel: Panel,
    lotka_config: DataConfig,
    lotka_panel: Panel,
) -> None:
    plain = build(small_config, small_learning, small_panel, "e_latent_ode").network
    assert (
        plain.encoder is None
        and is_trainable(plain.z0)
        and plain.z0.shape == (small_learning.network.latent_size,)
    )
    starts = jax.vmap(plain.latent_start)(jnp.asarray(small_panel.x[:6]))
    np.testing.assert_allclose(np.asarray(starts), np.asarray(starts[:1]).repeat(6, axis=0))

    read = build(lotka_config, small_learning, lotka_panel, "e_latent_ode").network
    assert read.z0 is None and is_trainable(read.encoder.layers[0].weight)
    starts = jax.vmap(read.latent_start)(jnp.asarray(lotka_panel.x[:6]))
    assert starts.shape == (6, small_learning.network.latent_size)
    assert float(jnp.abs(starts - starts[0]).max()) > 0.0


def test_the_encoder_costs_parameters_which_absorption_does_not_have(
    small_config: DataConfig, small_learning: LearningConfig, small_panel: Panel
) -> None:
    network = build(small_config, small_learning, small_panel, "e_latent_ode").network
    count = sum(leaf.size for leaf in jax.tree.leaves(eqx.filter(network, is_trainable)))
    n_latent = small_learning.network.latent_size
    parts = (network.network, network.decoder)
    assert count == n_latent + sum(
        leaf.size for part in parts for leaf in jax.tree.leaves(eqx.filter(part, is_trainable))
    )


@pytest.mark.parametrize("case", ["small", "lotka"])
def test_the_residual_holds_the_decoded_start_at_the_initial_value(
    case: str,
    small_config: DataConfig,
    small_learning: LearningConfig,
    small_panel: Panel,
    lotka_config: DataConfig,
    lotka_panel: Panel,
) -> None:
    config, panel = (small_config, small_panel) if case == "small" else (lotka_config, lotka_panel)
    model = build(config, small_learning, panel, "e_latent_ode")
    x = jnp.asarray(panel.subset("train").x)
    before = float(model.network.start_error(x))
    assert np.isfinite(before) and before > 0
    # it is a loss term: the objective has it, with its weight, and without it when it is switched off
    args = (
        jnp.asarray(panel.times),
        x,
        jnp.asarray(panel.subset("train").y),
        jnp.asarray(panel.subset("train").mask),
    )
    with_start, without = objective(model, *args, start=True), objective(model, *args, start=False)
    assert float(with_start - without) == pytest.approx(START_WEIGHT * before, rel=1e-4)
    # the gradient of the residual reaches the decoder and the start, and minimizing it holds the start
    params, static = eqx.partition(model.network, is_trainable)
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
    if case == "lotka":
        # the decoded starts of two trajectories with different initial values are far apart, at the values
        two = jnp.asarray(panel.x[:2])
        start = np.asarray(after.predict(jnp.asarray(panel.times[:1]), two))[:, 0, :]
        assert np.abs(start[0] - start[1]).max() > 0.1
        np.testing.assert_allclose(start, np.asarray(two), atol=0.15)
