"""The network of the NeuralODE-Proxy (variant D): a neural ODE on the observables.

The state of the ODE are the observables themselves, standardized. A multilayer
perceptron is the right-hand side `do/dt = f(o, p)`, autonomous: the time is no input, the
varying parameters of a patient are constant along the curve, and the curve comes from the solver
of `hybridode.setup.blocks.ode`. The initial value is not an input of the right-hand side and not trained:
it is known, an observable whose initial value varies reads it from the inputs, the others have a
reference value which is saved with the weights (`hybridode.setup.blocks.initial`).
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


class NeuralODE(PredictorBase):
    """Maps the inputs of a patient to the time courses of all observables by solving an ODE.

    The ODE runs in the time `tau = (t - start) / (end - start)`, so the training
    interval is `[0, 1]` and the right-hand side is of order 1.

    Attributes:
        time_range: The first and the last sampling time of the data.
        solver: Relative and absolute tolerance and largest number of steps of the solver.
        initial: The reference initial value of the observables which are not read from the inputs,
            standardized `(n_observables,)` (`reference_start`). Not trained.
        initial_columns: For each observable the column of the input vector which is its initial
            value, `-1` where there is none (then `initial` is used).
        field_columns: The columns of the input vector which the right-hand side sees: the varying
            parameters and the initial values which are no observable.
        scale_in: Scaling of the inputs of the patient.
        network: The right-hand side: standardized observables and scaled `field_columns` of the
            inputs to the derivative of the standardized observables; the time is no input.
        scale_out: Scaling of the observables; the ODE runs on scaled values.
    """

    # static: not part of the saved weights
    time_range: tuple[float, float] = eqx.field(static=True)
    solver: tuple[float, float, int] = eqx.field(static=True)
    initial_columns: tuple[int, ...] = eqx.field(static=True)
    field_columns: tuple[int, ...] = eqx.field(static=True)
    initial: np.ndarray
    scale_in: Scaler
    network: eqx.nn.MLP
    scale_out: Scaler

    @classmethod
    def create(
        cls, synthetic: SyntheticData, config: NetworkConfig, key: jax.Array, numerics: Numerics
    ) -> "NeuralODE":
        """A network with random weights, scaled to the training patients of the synthetic data.

        The solver has the tolerances of `numerics`, the `[numerics]` of the data file.
        """
        train = synthetic.subset("train")
        scale_out = output_scaler(train)
        n_observables = len(synthetic.y_names)
        columns = field_columns(synthetic)
        n_in = n_observables + len(columns)
        return cls(
            time_range=(float(synthetic.times[0]), float(synthetic.times[-1])),
            solver=numerics.solver,
            initial_columns=initial_columns(synthetic),
            field_columns=columns,
            initial=reference_start(train, scale_out),
            scale_in=Scaler.fit(train.x, synthetic.log_x),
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
        """The variant which this network is."""
        return "d_neural_ode"

    def _field(self, _tau: jax.Array, state: jax.Array, scaled_x: jax.Array) -> jax.Array:
        """The right-hand side, which does not depend on the time `_tau`."""
        return self.network(jnp.concatenate([state, scaled_x]))

    def start(self, x: jax.Array) -> jax.Array:
        """The standardized initial value of one patient: from the inputs, else the reference."""
        return start_value(self.initial, self.initial_columns, self.scale_out, x)

    def field_inputs(self, x: jax.Array) -> jax.Array:
        """The scaled inputs of one patient which the right-hand side sees."""
        return self.scale_in(x)[jnp.asarray(self.field_columns, dtype=int)]

    def curve(self, tau: jax.Array, x: jax.Array) -> jax.Array:
        """The standardized observables `(len(tau), n_observables)` of one patient at the increasing `tau`."""
        rtol, atol, max_steps = self.solver
        ts = jnp.concatenate([jnp.zeros(1), tau])
        states = integrate(self._field, self.start(x), ts, self.field_inputs(x), rtol, atol, max_steps)
        return states[1:]

    def steps(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The solver steps `(n_subjects,)` of each patient for the increasing `times`."""
        rtol, atol, max_steps = self.solver
        start, end = self.time_range
        ts = jnp.concatenate([jnp.zeros(1), jnp.maximum((times - start) / (end - start), 0.0)])
        return jax.vmap(
            lambda row: solver_steps(
                self._field, self.start(row), ts, self.field_inputs(row), rtol, atol, max_steps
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


def build(data: DataConfig, learning: LearningConfig, synthetic: SyntheticData) -> TrainedModel:
    """The untrained model of variant D, with the initial weights of the training seed."""
    key = jax.random.PRNGKey(training_seed(data, learning))
    network = NeuralODE.create(synthetic, learning.network, key, data.numerics)
    return TrainedModel(predictor=network, error=error_model(data, learning, network.scale_out.scale))


SPEC = VariantSpec(
    id="d_neural_ode",
    role="surrogate",
    trained=True,
    uses_solver=True,
    can_extrapolate=True,
    config_keys=(
        "network.output_scale",
        "training.horizons",
        "numerics.rtol",
        "numerics.atol",
        "numerics.max_steps",
    ),
    facts=(
        "NeuralODE-Proxy, an autonomous ODE on the observables whose right-hand side is a multilayer "
        "perceptron",
        "the right-hand side of the model is replaced by a network on the observables; the initial value is "
        "known and not trained",
        "autonomous right-hand side (the time is no input), known initial value, the numerics of the data "
        "file; positivity and mass balance are only learned",
    ),
    build=build,
    diagnostics=("field_check",),
)
