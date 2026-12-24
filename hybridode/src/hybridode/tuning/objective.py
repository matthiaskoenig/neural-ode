"""The objective which the training minimizes: the loss functions and the loss of a model."""

from typing import Protocol

import jax
import jax.numpy as jnp

from hybridode.setup.blocks.error_model import ErrorModel
from hybridode.setup.blocks.scaling import Scaler

#: smallest value of the logarithmic loss, as a fraction of the scale of the observable
LOG_FLOOR = 1e-2
#: weight of the residual which holds the decoded start of a latent ODE at the initial value, in the
#: loss of a standardized observable
START_WEIGHT = 1.0


def _weighted_mean(terms: jax.Array, mask: jax.Array, weights: jax.Array | None) -> jax.Array:
    """Mean of the terms of the measurements which exist; the last axis is the observable.

    Without `weights` every measurement counts the same; with them an observable counts as much as
    its weight, so the weights 1 for all are the plain mean.
    """
    weight = jnp.where(mask, 1.0 if weights is None else weights, 0.0)
    return jnp.sum(jnp.where(mask, terms, 0.0) * weight) / jnp.sum(weight)


def gaussian_nll(
    prediction: jax.Array,
    observation: jax.Array,
    sigma: jax.Array,
    mask: jax.Array,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Mean negative log-likelihood of the measurements which exist, without the constant `0.5 ln(2 pi)`.

    The constant is left out as `02-model_setup.md` Table 2.1 has it: it changes no gradient and no
    choice. The evaluation reports the likelihood of the density, which is this plus
    `setup.blocks.metrics.HALF_LOG_2PI`.

    Args:
        prediction: Predicted values.
        observation: Measurements, of the shape of `prediction`; values without
            a measurement are ignored and may be anything finite.
        sigma: Standard deviation of every measurement, of the same shape.
        mask: Which measurements exist, of the same shape.
        weights: Weight of every observable `(n_observables,)`, 1 where `None`.
    """
    residual = jnp.where(mask, (observation - prediction) / sigma, 0.0)
    terms = jnp.log(sigma) + 0.5 * residual**2
    return _weighted_mean(terms, mask, weights)


def mean_squared_error(
    prediction: jax.Array,
    observation: jax.Array,
    scale: jax.Array,
    mask: jax.Array,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Mean squared error of the measurements which exist, in units of the scale of each observable.

    Args:
        prediction: Predicted values `(..., n_observables)`.
        observation: Measurements, of the shape of `prediction`; values without
            a measurement are ignored and may be anything finite.
        scale: Scale of every observable `(n_observables,)`, so that each
            contributes in its own units.
        mask: Which measurements exist, of the shape of `prediction`.
        weights: Weight of every observable `(n_observables,)`, 1 where `None`.
    """
    residual = jnp.where(mask, (observation - prediction) / scale, 0.0)
    return _weighted_mean(residual**2, mask, weights)


def mean_squared_log_error(
    prediction: jax.Array,
    observation: jax.Array,
    scale: jax.Array,
    mask: jax.Array,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Mean squared error of the logarithms of the measurements which exist.

    The logarithm is taken of `max(value, 0) + eps` with `eps` the fraction `LOG_FLOOR` of the
    scale of the observable, so zero and slightly negative values are finite, and the error of a
    value is relative to its size: the late, small concentrations count as much as the peak.

    Args:
        prediction: Predicted values `(..., n_observables)`.
        observation: Measurements, of the shape of `prediction`; values without
            a measurement are ignored and may be anything finite.
        scale: Scale of every observable `(n_observables,)`.
        mask: Which measurements exist, of the shape of `prediction`.
        weights: Weight of every observable `(n_observables,)`, 1 where `None`.
    """
    floor = LOG_FLOOR * scale
    residual = jnp.log(jnp.maximum(prediction, 0.0) + floor) - jnp.log(jnp.maximum(observation, 0.0) + floor)
    return _weighted_mean(jnp.where(mask, residual, 0.0) ** 2, mask, weights)


class Network(Protocol):
    """What the loss needs of a network: a prediction and the scale of the observables."""

    scale_out: Scaler

    def predict(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The time courses `(n_subjects, n_times, n_observables)` of the patients `x`."""
        ...

    def start_error(self, x: jax.Array) -> jax.Array:
        """The residual of the start of the model, zero unless the variant has one."""
        ...


class Proxy(Protocol):
    """What the loss needs of a model: the predictor and the error model of the measurements.

    Every `TrainedModel` of `hybridode.setup.variants` satisfies this, whichever variant it holds.
    """

    predictor: Network
    error: ErrorModel


def objective(
    model: Proxy,
    times: jax.Array,
    x: jax.Array,
    y: jax.Array,
    mask: jax.Array,
    kind: str = "nll",
    weights: jax.Array | None = None,
    start: bool = True,
) -> jax.Array:
    """The loss of the measurements `y` of the patients `x`.

    `nll` is the negative log-likelihood under the error model (which is trained
    with the network unless it is fixed); `mse` the mean squared error in units of
    the scale of each observable and `mse_log` the mean squared error of the
    logarithms, both of which leave the error model as it is. `weights` are the
    weights of the observables, 1 where `None`. A network which has a `start_error` (the latent ODE:
    its decoded initial state is held at the initial value) adds it, with `START_WEIGHT`, unless
    `start` is false, which the choice of a checkpoint by the error alone uses.
    """
    prediction = model.predictor.predict(times, x)
    scale = model.predictor.scale_out.scale
    if kind == "mse":
        value = mean_squared_error(prediction, y, scale, mask, weights)
    elif kind == "mse_log":
        value = mean_squared_log_error(prediction, y, scale, mask, weights)
    else:
        value = gaussian_nll(prediction, y, model.error.sigma(prediction), mask, weights)
    return value + START_WEIGHT * model.predictor.start_error(x) if start else value
