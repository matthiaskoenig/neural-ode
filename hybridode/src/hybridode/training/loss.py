"""The loss which the training minimizes."""

from typing import Protocol

import jax

from hybridode.mlcore.loss import ErrorModel, gaussian_nll, mean_squared_error
from hybridode.mlcore.scaling import Scaler


class Network(Protocol):
    """What the loss needs of a network: a prediction and the scale of the observables."""

    scale_out: Scaler

    def predict(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The time courses `(n_subjects, n_times, n_observables)` of the patients `x`."""
        ...


class Surrogate(Protocol):
    """What the loss needs of a model: the network and the error model of the measurements.

    Every variant of `hybridode.variants` satisfies this, whichever network it holds.
    """

    network: Network
    error: ErrorModel


def loss(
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
