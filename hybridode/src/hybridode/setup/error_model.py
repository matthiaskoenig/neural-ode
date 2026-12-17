"""The error model of the measurements: a standard deviation which grows with the value."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.config import DataConfig
from hybridode.setup.config import LearningConfig

#: smallest parts of a fixed error model, in units of the scale and of the value; the softplus
#: parametrization cannot hold exactly zero
FLOOR = 1e-3


def _inverse_softplus(value: np.ndarray) -> np.ndarray:
    return np.log(np.expm1(value))


class ErrorModel(eqx.Module):
    """The combined error model `sigma = additive + proportional * |prediction|` per observable.

    Both parts are trained with the network, as positive numbers through a
    softplus. The additive part is in units of `scale`, the scale of each
    observable, so the same initial value fits every observable. A fixed error
    model holds numpy arrays instead, which `fit` leaves alone like every constant.

    Attributes:
        raw_additive: Additive part before the softplus, in units of `scale`.
        raw_proportional: Proportional part before the softplus.
        scale: Scale of every observable (not trained).
    """

    raw_additive: jax.Array
    raw_proportional: jax.Array
    scale: np.ndarray

    @classmethod
    def create(
        cls,
        scale: np.ndarray,
        additive: float | np.ndarray = 1.0,
        proportional: float | np.ndarray = 0.05,
        trained: bool = True,
    ) -> "ErrorModel":
        """An error model which starts as a constant sigma of about the scale of the observable.

        The loss is then close to a mean squared error of the scaled values at
        first, which keeps the start of the training stable.

        Args:
            scale: Scale of every observable.
            additive: Additive part in units of `scale`, one number or one per observable.
            proportional: Proportional part, one number or one per observable.
            trained: `False` makes an error model which is not trained.
        """
        ones = np.ones_like(np.asarray(scale, dtype=float))
        raw_additive = _inverse_softplus(additive * ones)
        raw_proportional = _inverse_softplus(proportional * ones)
        if trained:
            raw_additive, raw_proportional = jnp.asarray(raw_additive), jnp.asarray(raw_proportional)
        return cls(
            raw_additive=raw_additive,
            raw_proportional=raw_proportional,
            scale=np.asarray(scale, dtype=float),
        )

    @property
    def additive(self) -> jax.Array:
        """Additive part in the units of the observables."""
        return self.scale * jax.nn.softplus(self.raw_additive)

    @property
    def proportional(self) -> jax.Array:
        """Proportional part."""
        return jax.nn.softplus(self.raw_proportional)

    def sigma(self, prediction: jax.Array) -> jax.Array:
        """Standard deviation of the measurements of predictions `(..., n_observables)`."""
        return self.additive + self.proportional * jnp.abs(prediction)


def error_model(data: DataConfig, learning: LearningConfig, scale: np.ndarray) -> ErrorModel:
    """The error model of a run: trained from the usual start, or fixed to the noise of the data.

    The fixed one has the additive and proportional part of every observable of the data, each at
    least `FLOOR` (in units of the scale and of the value) because the parametrization is positive.
    """
    if learning.training.noise == "free":
        return ErrorModel.create(scale)
    observables = list(data.observables.values())
    additive = np.array([observable.additive for observable in observables]) / np.asarray(scale)
    proportional = np.array([observable.proportional for observable in observables])
    return ErrorModel.create(
        scale, np.maximum(additive, FLOOR), np.maximum(proportional, FLOOR), trained=False
    )
