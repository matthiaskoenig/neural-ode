"""The objective of the fit of the mechanistic model: the weighted residuals as a function of the parameters.

The parameters are the inputs of the model which a fit adjusts (`DataConfig.fit_parameters`). The
optimizer works on their logarithm where the configuration says so, as the fit of the published model
does (log10), so a parameter which spans orders of magnitude is searched evenly. The residuals and the
weights are those of `shared.fit_metrics`, so the cost the fit minimizes is the cost the report states.
"""

import jax
import jax.numpy as jnp
import numpy as np
from sbml2jax.model import JaxModel, SolverSettings

from hybridode.data.config import FitParameter
from hybridode.data.fitdata import ALL, FitData
from hybridode.mechanistic.predict import Predictor
from hybridode.shared.fit_metrics import COST_KINDS, residuals

#: cost reported for a parameter set whose simulation fails, so a line search steps back
FAILED = 1e30


class Objective:
    """Half the sum of the squared weighted residuals of the training curves, as a function of the parameters.

    The parameter vector `u` of the optimizer holds the log10 of a logarithmic parameter and the value of
    the others, in the order of `names`.
    """

    def __init__(
        self,
        model: JaxModel,
        data: FitData,
        settings: SolverSettings,
        parameters: dict[str, FitParameter],
        kinds: tuple[str, ...] = (*COST_KINDS, ALL),
    ) -> None:
        """Prepares the simulation of the curves which enter the cost.

        Args:
            model: The model with the values of every input which is not fitted.
            data: The measurements; the curves of the kinds in `kinds` enter the cost.
            settings: The solver settings of the simulation.
            parameters: The fitted inputs with their bounds.
            kinds: The kinds of curves which enter the cost.

        Raises:
            ValueError: No curve is of the kinds, or a parameter is not an input of the model.
        """
        self.data = data.of_kinds(*kinds)
        if not len(self.data):
            raise ValueError(f"no curve is of the kinds {kinds}; the data have {data.kinds}")
        self.model, self.settings, self.parameters = model, settings, parameters
        self.names = tuple(parameters)
        self.log = np.asarray([p.log for p in parameters.values()])
        self.predictor = Predictor(model, self.data, settings, self.names)
        factors = residuals(self.data, np.zeros(len(self.data)))
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.sqrt(factors.weight) / factors.curve_mean
        self.scale = jnp.asarray(np.where(np.isfinite(scale), scale, 0.0))
        self.value = jnp.asarray(self.data.value)
        self.lower = self.to_u(np.asarray([p.lower for p in parameters.values()]))
        self.upper = self.to_u(np.asarray([p.upper for p in parameters.values()]))

    def to_u(self, theta: np.ndarray) -> np.ndarray:
        """The parameter vector of the optimizer for the values of the parameters."""
        return np.where(self.log, np.log10(np.where(self.log, theta, 1.0)), theta)

    def to_theta(self, u: jax.Array | np.ndarray) -> jax.Array:
        """The values of the parameters for the vector of the optimizer."""
        u = jnp.asarray(u)
        return jnp.where(self.log, 10.0 ** jnp.where(self.log, u, 0.0), u)

    def current(self) -> np.ndarray:
        """The values the model has now, `(n_parameters,)`; for simulated data they are the truth."""
        index = [self.model.module.INPUTS.index(name) for name in self.names]
        return np.asarray(self.model.p)[index]

    def residuals(self, u: jax.Array) -> jax.Array:
        """The weighted residual of every point of the training curves."""
        return self.scale * (self.value - self.predictor(self.to_theta(u)))

    def cost(self, u: jax.Array) -> jax.Array:
        """Half the sum of the squared weighted residuals."""
        return 0.5 * jnp.sum(self.residuals(u) ** 2)

    def value_and_grad(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        """The cost and its gradient, for an optimizer; a simulation which fails costs `FAILED`."""
        cost, grad = jax.value_and_grad(self.cost)(jnp.asarray(u))
        if not (np.isfinite(cost) and np.all(np.isfinite(grad))):
            return FAILED, np.zeros(len(u))
        return float(cost), np.asarray(grad, dtype=float)
