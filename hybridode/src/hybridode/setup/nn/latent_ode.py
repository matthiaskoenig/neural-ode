"""The network of the LatentODE-Surrogate (B2): a neural ODE on a latent state.

Three networks instead of the one of variant B1: an encoder sets the initial value
of a latent state from the inputs of a patient, a multilayer perceptron is its
right-hand side, and a decoder reads the standardized observables off it. The
latent state can carry what is not observed, which the observables of B1 cannot,
and its initial value depends on the patient, which B1's does not.

The three networks have the hidden layers of the same network file as every other
variant; `latent_size` only says how many components the state has. The last layer
of the decoder starts small (`DECODER_SCALE`), so the first curves are flat instead
of wild, but not zero: with a zero last layer the output would not depend on the
latent state and neither the encoder nor the right-hand side would get a gradient
in the first step.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from hybridode.data.config import Numerics
from hybridode.data.dataset import Panel
from hybridode.setup.config import NetworkConfig
from hybridode.setup.mlp import mlp
from hybridode.setup.nn.simple_nn import output_scaler
from hybridode.setup.ode import integrate, solver_steps
from hybridode.setup.scaling import Scaler

#: the weights and biases of the last decoder layer are scaled by this at initialization
DECODER_SCALE = 0.01


class LatentODE(eqx.Module):
    """Maps the inputs of a patient to the time courses of all observables by solving an ODE.

    The ODE runs in the time `tau = (t - start) / (end - start)` on a latent state
    of `latent_size` components, as in `NeuralODE`, and the observables are
    standardized the same way.

    Attributes:
        time_range: The first and the last sampling time of the data.
        time_input: Whether the time (as `tau`) is an input of the right-hand side.
        solver: Relative and absolute tolerance and largest number of steps of the solver.
        scale_in: Scaling of the inputs of the patient.
        encoder: Scaled inputs to the initial value of the latent state.
        network: The right-hand side: latent state, scaled inputs (and `tau`) to
            the derivative of the latent state.
        decoder: Latent state to the standardized observables.
        scale_out: Scaling of the observables; the decoder gives scaled values.
    """

    # static: not part of the saved weights
    time_range: tuple[float, float] = eqx.field(static=True)
    time_input: bool = eqx.field(static=True)
    solver: tuple[float, float, int] = eqx.field(static=True)
    scale_in: Scaler
    encoder: eqx.nn.MLP
    network: eqx.nn.MLP
    decoder: eqx.nn.MLP
    scale_out: Scaler

    @classmethod
    def create(cls, panel: Panel, config: NetworkConfig, key: jax.Array, numerics: Numerics) -> "LatentODE":
        """A network with random weights, scaled to the training patients of the panel.

        The solver has the tolerances of `numerics`, the `[numerics]` of the data file.
        """
        train = panel.subset("train")
        n_latent = config.latent_size
        n_inputs = len(panel.x_names)
        keys = jax.random.split(key, 3)
        shape = (config.width, config.depth, config.activation)
        return cls(
            time_range=(float(panel.times[0]), float(panel.times[-1])),
            time_input=config.time_input,
            solver=numerics.solver,
            scale_in=Scaler.fit(train.x, panel.log_x),
            encoder=mlp(n_inputs, n_latent, *shape, keys[0]),
            network=mlp(n_latent + n_inputs + int(config.time_input), n_latent, *shape, keys[1]),
            decoder=mlp(
                n_latent,
                len(panel.y_names),
                *shape,
                keys[2],
                last_scale=DECODER_SCALE if config.output_scale is None else config.output_scale,
            ),
            scale_out=output_scaler(train),
        )

    @property
    def output(self) -> str:
        """The variant, in the place of the output form of the SimpleNN-Surrogate."""
        return "latent_ode"

    def _field(self, tau: jax.Array, state: jax.Array, scaled_x: jax.Array) -> jax.Array:
        """The right-hand side of the latent state in `tau`."""
        features = [state, scaled_x, *([tau[None]] if self.time_input else [])]
        return self.network(jnp.concatenate(features))

    def curve(self, tau: jax.Array, x: jax.Array) -> jax.Array:
        """The standardized observables `(len(tau), n_observables)` of one patient at the increasing `tau`."""
        rtol, atol, max_steps = self.solver
        scaled_x = self.scale_in(x)
        # the solve starts at tau = 0 whatever the first requested time is
        ts = jnp.concatenate([jnp.zeros(1), tau])
        states = integrate(self._field, self.encoder(scaled_x), ts, scaled_x, rtol, atol, max_steps)
        return jax.vmap(self.decoder)(states[1:])

    def steps(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The solver steps `(n_subjects,)` of each patient for the increasing `times`."""
        rtol, atol, max_steps = self.solver
        start, end = self.time_range
        ts = jnp.concatenate([jnp.zeros(1), jnp.maximum((times - start) / (end - start), 0.0)])

        def count(row: jax.Array) -> jax.Array:
            scaled_x = self.scale_in(row)
            return solver_steps(self._field, self.encoder(scaled_x), ts, scaled_x, rtol, atol, max_steps)

        return jax.vmap(count)(x)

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
