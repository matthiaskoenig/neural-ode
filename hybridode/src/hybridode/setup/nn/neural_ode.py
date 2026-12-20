"""The network of the NeuralODE-Surrogate (B1): a neural ODE on the observables.

The state of the ODE are the observables themselves, standardized. A multilayer
perceptron is the right-hand side `do/dt = f(o, x)` (with the time as a further
input if `time_input`), the inputs `x` of a patient are constant along the
curve, and the curve comes from the solver of `hybridode.setup.ode`. The initial value is
the mean of the training measurements at the first time, a constant which is
saved with the weights but not trained.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.config import Numerics
from hybridode.data.dataset import Panel
from hybridode.setup.config import NetworkConfig
from hybridode.setup.mlp import mlp
from hybridode.setup.nn.simple_nn import output_scaler
from hybridode.setup.ode import integrate, solver_steps
from hybridode.setup.scaling import Scaler


class NeuralODE(eqx.Module):
    """Maps the inputs of a patient to the time courses of all observables by solving an ODE.

    The ODE runs in the time `tau = (t - start) / (end - start)`, so the training
    interval is `[0, 1]` and the right-hand side is of order 1.

    Attributes:
        time_range: The first and the last sampling time of the data.
        time_input: Whether the time (as `tau`) is an input of the right-hand side.
        solver: Relative and absolute tolerance and largest number of steps of the solver.
        initial: The initial value, standardized `(n_observables,)`: the mean of the
            training measurements at the first time. Not trained.
        scale_in: Scaling of the inputs of the patient.
        network: The right-hand side: standardized observables, scaled inputs
            (and `tau`) to the derivative of the standardized observables.
        scale_out: Scaling of the observables; the ODE runs on scaled values.
    """

    # static: not part of the saved weights
    time_range: tuple[float, float] = eqx.field(static=True)
    time_input: bool = eqx.field(static=True)
    solver: tuple[float, float, int] = eqx.field(static=True)
    initial: np.ndarray
    scale_in: Scaler
    network: eqx.nn.MLP
    scale_out: Scaler

    @classmethod
    def create(cls, panel: Panel, config: NetworkConfig, key: jax.Array, numerics: Numerics) -> "NeuralODE":
        """A network with random weights, scaled to the training patients of the panel.

        The solver has the tolerances of `numerics`, the `[numerics]` of the data file.
        """
        train = panel.subset("train")
        scale_out = output_scaler(train)
        n_observables = len(panel.y_names)
        n_in = n_observables + len(panel.x_names) + int(config.time_input)
        return cls(
            time_range=(float(panel.times[0]), float(panel.times[-1])),
            time_input=config.time_input,
            solver=numerics.solver,
            initial=_initial_value(train, scale_out),
            scale_in=Scaler.fit(train.x, panel.log_x),
            network=mlp(
                n_in,
                n_observables,
                config.width,
                config.depth,
                config.activation,
                key,
                last_scale=config.output_scale,
            ),
            scale_out=scale_out,
        )

    @property
    def output(self) -> str:
        """The variant, in the place of the output form of the SimpleNN-Surrogate."""
        return "neural_ode"

    def _field(self, tau: jax.Array, state: jax.Array, scaled_x: jax.Array) -> jax.Array:
        """The right-hand side in `tau`."""
        features = [state, scaled_x, *([tau[None]] if self.time_input else [])]
        return self.network(jnp.concatenate(features))

    def curve(self, tau: jax.Array, x: jax.Array) -> jax.Array:
        """The standardized observables `(len(tau), n_observables)` of one patient at the increasing `tau`."""
        rtol, atol, max_steps = self.solver
        ts = jnp.concatenate([jnp.zeros(1), tau])
        states = integrate(
            self._field, jnp.asarray(self.initial), ts, self.scale_in(x), rtol, atol, max_steps
        )
        return states[1:]

    def steps(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The solver steps `(n_subjects,)` of each patient for the increasing `times`."""
        rtol, atol, max_steps = self.solver
        start, end = self.time_range
        ts = jnp.concatenate([jnp.zeros(1), jnp.maximum((times - start) / (end - start), 0.0)])
        return jax.vmap(
            lambda row: solver_steps(
                self._field, jnp.asarray(self.initial), ts, self.scale_in(row), rtol, atol, max_steps
            )
        )(x)

    def predict(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The time courses `(n_subjects, n_times, n_observables)` of patients `(n_subjects, n_inputs)`.

        The times may come in any order. A time after the last sampling time is
        extrapolated by the ODE.

        Raises:
            RuntimeError: A time lies before the first sampling time (checked when the
                function runs, also under `jax.jit`).
        """
        start, end = self.time_range
        raw = (times - start) / (end - start)
        # a time before the start is an error below; the solver gets a valid time meanwhile
        tau = jnp.maximum(raw, 0.0)
        order = jnp.argsort(tau)
        curves = jax.vmap(lambda row: self.curve(tau[order], row))(x)[:, jnp.argsort(order)]
        message = f"the network predicts only times from {start:g}"
        outside = jnp.any(raw < -1e-6)
        return eqx.error_if(self.scale_out.inverse(curves), outside, message)


def _initial_value(train: Panel, scale_out: Scaler) -> np.ndarray:
    """The standardized mean of the training measurements at the first time, per observable."""
    first = np.where(train.mask[:, 0], train.y[:, 0], np.nan)
    mean = np.nanmean(first, axis=0)
    # an observable without a measurement at the first time starts at the mean of all its values
    mean = np.where(np.isnan(mean), scale_out.shift, mean)
    return (mean - scale_out.shift) / scale_out.scale
