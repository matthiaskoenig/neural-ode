"""The objective which the training minimizes: the loss functions and the loss of a model."""

from typing import Protocol

import jax
import jax.numpy as jnp

from hybridode.setup.error_model import ErrorModel
from hybridode.setup.scaling import Scaler


def gaussian_nll(
    prediction: jax.Array, observation: jax.Array, sigma: jax.Array, mask: jax.Array
) -> jax.Array:
    """Mean negative log-likelihood of the measurements which exist.

    Args:
        prediction: Predicted values.
        observation: Measurements, of the shape of `prediction`; values without
            a measurement are ignored and may be anything finite.
        sigma: Standard deviation of every measurement, of the same shape.
        mask: Which measurements exist, of the same shape.
    """
    residual = jnp.where(mask, (observation - prediction) / sigma, 0.0)
    terms = jnp.log(sigma) + 0.5 * residual**2 + 0.5 * jnp.log(2 * jnp.pi)
    return jnp.sum(jnp.where(mask, terms, 0.0)) / jnp.sum(mask)


def mean_squared_error(
    prediction: jax.Array, observation: jax.Array, scale: jax.Array, mask: jax.Array
) -> jax.Array:
    """Mean squared error of the measurements which exist, in units of the scale of each observable.

    Args:
        prediction: Predicted values `(..., n_observables)`.
        observation: Measurements, of the shape of `prediction`; values without
            a measurement are ignored and may be anything finite.
        scale: Scale of every observable `(n_observables,)`, so that each
            contributes in its own units.
        mask: Which measurements exist, of the shape of `prediction`.
    """
    residual = jnp.where(mask, (observation - prediction) / scale, 0.0)
    return jnp.sum(residual**2) / jnp.sum(mask)


class Network(Protocol):
    """What the loss needs of a network: a prediction and the scale of the observables."""

    scale_out: Scaler

    def predict(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The time courses `(n_subjects, n_times, n_observables)` of the patients `x`."""
        ...


class Surrogate(Protocol):
    """What the loss needs of a model: the network and the error model of the measurements.

    Every variant of `hybridode.setup.variants` satisfies this, whichever network it holds.
    """

    network: Network
    error: ErrorModel


def objective(
    model: Surrogate,
    times: jax.Array,
    x: jax.Array,
    y: jax.Array,
    mask: jax.Array,
    kind: str = "nll",
) -> jax.Array:
    """The loss of the measurements `y` of the patients `x`.

    `nll` is the negative log-likelihood under the error model, which is
    trained with the network; `mse` the mean squared error in units of the
    scale of each observable, which leaves the error model as it is.
    """
    prediction = model.network.predict(times, x)
    if kind == "mse":
        return mean_squared_error(prediction, y, model.network.scale_out.scale, mask)
    return gaussian_nll(prediction, y, model.error.sigma(prediction), mask)
