"""The network of the LatentODE-Proxy (variant E): a neural ODE on a latent state.

Two networks and a start vector instead of the one network of variant D: a multilayer
perceptron is the right-hand side of a latent state, and a decoder reads the standardized
observables off it; the latent state can carry what is not observed, which the observables of D cannot.

The initial value of the observables is known and not trained, as in D (`hybridode.setup.blocks.initial`):
where it is the same for every trajectory the latent start is a trained vector `z0` whose decoded value
is held at it by a residual in the loss, `start_error`. Where an observable has an initial value which
varies between the trajectories (Lotka-Volterra, the dose of absorption), the initial value is that of
the patient, and an encoder from the inputs `(u0, p)` sets the latent start instead of `z0`; there is
no residual then. The vector field sees the latent state and the
varying parameters only. Whether the encoder is built is a property of the data
(`initial_columns(synthetic)`), never of the variant.

The networks have the hidden layers of the same network file as every other
variant; `latent_size` only says how many components the state has. The last layer
of the decoder starts small (`DECODER_SCALE`), so the first curves are flat instead
of wild, but not zero: with a zero last layer the output would not depend on the
latent state and neither the start nor the right-hand side would get a gradient
in the first step.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.config import DataConfig, Numerics
from hybridode.data.dataset import SyntheticData
from hybridode.setup.blocks.error_model import error_model
from hybridode.setup.blocks.initial import field_columns, initial_columns, reference_start, start_value
from hybridode.setup.blocks.mlp import mlp
from hybridode.setup.blocks.ode import integrate, solver_steps
from hybridode.setup.blocks.scaling import Scaler, output_scaler
from hybridode.setup.config import LearningConfig, NetworkConfig, training_seed
from hybridode.setup.variants.base import PredictorBase, TrainedModel, VariantSpec

#: the weights and biases of the last decoder layer are scaled by this at initialization
DECODER_SCALE = 0.01
#: the standard deviation of the random initial latent state `z0`
START_SCALE = 0.1


class LatentODE(PredictorBase):
    """Maps the inputs of a patient to the time courses of all observables by solving an ODE.

    The ODE runs in the time `tau = (t - start) / (end - start)` on a latent state
    of `latent_size` components, as in `NeuralODE`, and the observables are
    standardized the same way.

    Attributes:
        time_range: The first and the last sampling time of the data.
        solver: Relative and absolute tolerance and largest number of steps of the solver.
        initial_columns: For each observable the column of the input vector which is its initial
            value, `-1` where there is none.
        field_columns: The columns of the input vector which the right-hand side sees: the varying
            parameters and the initial values which are no observable.
        initial: The reference initial value of the observables which are not read from the inputs,
            standardized (`reference_start`). Not trained.
        scale_in: Scaling of the inputs of the patient.
        encoder: Scaled inputs to the initial value of the latent state; `None` unless an
            observable has an initial value which varies.
        z0: The initial value of the latent state where there is no encoder, trained.
        network: The right-hand side: latent state and scaled `field_columns` of the inputs to the
            derivative of the latent state; the time is no input.
        decoder: Latent state to the standardized observables.
        scale_out: Scaling of the observables; the decoder gives scaled values.
    """

    # static: not part of the saved weights
    time_range: tuple[float, float] = eqx.field(static=True)
    solver: tuple[float, float, int] = eqx.field(static=True)
    initial_columns: tuple[int, ...] = eqx.field(static=True)
    field_columns: tuple[int, ...] = eqx.field(static=True)
    initial: np.ndarray
    scale_in: Scaler
    encoder: eqx.nn.MLP | None
    z0: jax.Array | None
    network: eqx.nn.MLP
    decoder: eqx.nn.MLP
    scale_out: Scaler

    @classmethod
    def create(
        cls, synthetic: SyntheticData, config: NetworkConfig, key: jax.Array, numerics: Numerics
    ) -> "LatentODE":
        """A network with random weights, scaled to the training patients of the synthetic data.

        The solver has the tolerances of `numerics`, the `[numerics]` of the data file.
        """
        train = synthetic.subset("train")
        n_latent = config.latent_size
        n_inputs = len(synthetic.x_names)
        keys = jax.random.split(key, 4)
        shape = (config.width, config.depth, config.activation)
        columns = initial_columns(synthetic)
        field = field_columns(synthetic)
        reads_inputs = any(column >= 0 for column in columns)
        scale_out = output_scaler(train)
        return cls(
            time_range=(float(synthetic.times[0]), float(synthetic.times[-1])),
            solver=numerics.solver,
            initial_columns=columns,
            field_columns=field,
            initial=reference_start(train, scale_out),
            scale_in=Scaler.fit(train.x, synthetic.log_x),
            encoder=mlp(n_inputs, n_latent, *shape, keys[0]) if reads_inputs else None,
            z0=None if reads_inputs else START_SCALE * jax.random.normal(keys[3], (n_latent,)),
            network=mlp(n_latent + len(field), n_latent, *shape, keys[1]),
            decoder=mlp(
                n_latent,
                len(synthetic.y_names),
                *shape,
                keys[2],
                last_scale=DECODER_SCALE if config.output_scale is None else config.output_scale,
            ),
            scale_out=scale_out,
        )

    @property
    def output(self) -> str:
        """The variant which this network is."""
        return "e_latent_ode"

    def _field(self, _tau: jax.Array, state: jax.Array, scaled_x: jax.Array) -> jax.Array:
        """The right-hand side of the latent state, which does not depend on the time `_tau`."""
        return self.network(jnp.concatenate([state, scaled_x]))

    def field_inputs(self, x: jax.Array) -> jax.Array:
        """The scaled inputs of one patient which the right-hand side sees."""
        return self.scale_in(x)[jnp.asarray(self.field_columns, dtype=int)]

    def latent_start(self, x: jax.Array) -> jax.Array:
        """The initial latent state of one patient: the encoder of the inputs, or the trained `z0`."""
        return self.z0 if self.encoder is None else self.encoder(self.scale_in(x))

    def start_error(self, x: jax.Array) -> jax.Array:
        """The mean squared distance of the decoded latent start from the initial value, over patients `x`.

        In standardized units, over the patients and the observables: the residual which holds the
        decoded start at the initial value (the reference), added to the loss. It exists only where the
        latent start is the one trained vector `z0` of all patients, whose initial value is the same
        (`encoder is None`); with an encoder the start follows the initial value of each patient and
        there is no such penalty (`02-model_setup.md` 2.5): the result is zero.
        """
        if self.encoder is not None:
            return jnp.zeros(())
        decoded = jax.vmap(lambda row: self.decoder(self.latent_start(row)))(x)
        target = jax.vmap(lambda row: start_value(self.initial, self.initial_columns, self.scale_out, row))(x)
        return jnp.mean((decoded - target) ** 2)

    def curve(self, tau: jax.Array, x: jax.Array) -> jax.Array:
        """The standardized observables `(len(tau), n_observables)` of one patient at the increasing `tau`."""
        rtol, atol, max_steps = self.solver
        scaled_x = self.field_inputs(x)
        # the solve starts at tau = 0 whatever the first requested time is
        ts = jnp.concatenate([jnp.zeros(1), tau])
        states = integrate(self._field, self.latent_start(x), ts, scaled_x, rtol, atol, max_steps)
        return jax.vmap(self.decoder)(states[1:])

    def steps(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The solver steps `(n_subjects,)` of each patient for the increasing `times`."""
        rtol, atol, max_steps = self.solver
        start, end = self.time_range
        ts = jnp.concatenate([jnp.zeros(1), jnp.maximum((times - start) / (end - start), 0.0)])

        def count(row: jax.Array) -> jax.Array:
            scaled_x = self.field_inputs(row)
            return solver_steps(self._field, self.latent_start(row), ts, scaled_x, rtol, atol, max_steps)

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


def build(data: DataConfig, learning: LearningConfig, synthetic: SyntheticData) -> TrainedModel:
    """The untrained model of variant E, with the initial weights of the training seed."""
    key = jax.random.PRNGKey(training_seed(data, learning))
    network = LatentODE.create(synthetic, learning.network, key, data.numerics)
    return TrainedModel(predictor=network, error=error_model(data, learning, network.scale_out.scale))


SPEC = VariantSpec(
    id="e_latent_ode",
    role="surrogate",
    trained=True,
    uses_solver=True,
    can_extrapolate=True,
    config_keys=(
        "network.output_scale",
        "network.latent_size",
        "training.horizons",
        "numerics.rtol",
        "numerics.atol",
        "numerics.max_steps",
    ),
    facts=(
        "LatentODE-Proxy, an autonomous ODE on a latent state with a multilayer perceptron as right-hand "
        "side, and a decoder to the observables",
        "the right-hand side and the state of the model are replaced by a latent state of the size of "
        "`latent_size`, which can carry what is not observed",
        "autonomous right-hand side (the time is no input), the initial value of the observables tied to "
        "the data, the numerics of the data file; positivity and mass balance are only learned",
    ),
    build=build,
    diagnostics=("latent_inputs",),
)
