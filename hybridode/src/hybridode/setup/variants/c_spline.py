"""Variant C, `c_spline`: a plain network from the inputs of a patient to the coefficients of a spline.

The network has one output per basis function and observable: the curve is the sum of the basis functions
weighted with these coefficients, smooth by construction. The basis functions are cubic B-splines in
`u = log1p((time - start) / time_step)` with equally spaced knots, so they are dense early. The curve is
defined within the sampling times only.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.setup.blocks.error_model import error_model
from hybridode.setup.blocks.mlp import mlp
from hybridode.setup.blocks.scaling import Scaler, output_scaler
from hybridode.setup.config import LearningConfig, NetworkConfig, training_seed
from hybridode.setup.variants.base import PredictorBase, TrainedModel, VariantSpec


class Spline(PredictorBase):
    """Maps the inputs of a patient to the coefficients of a cubic spline per observable.

    Attributes:
        knots: The knots of the splines in `u`.
        time_range: The first and the last sampling time.
        time_step: The smallest sampling interval, the unit of the logarithmic time.
        scale_in: Scaling of the inputs of the patient.
        network: The multilayer perceptron from the scaled inputs to the coefficients.
        scale_out: Scaling of the observables; the network predicts scaled values.
    """

    # static: not part of the saved weights
    knots: tuple[float, ...] = eqx.field(static=True)
    time_range: tuple[float, float] = eqx.field(static=True)
    time_step: float
    scale_in: Scaler
    network: eqx.nn.MLP
    scale_out: Scaler

    @classmethod
    def create(cls, synthetic: SyntheticData, config: NetworkConfig, key: jax.Array) -> "Spline":
        """A network with random weights, scaled to the training patients of the synthetic data."""
        train = synthetic.subset("train")
        time_range = (float(synthetic.times[0]), float(synthetic.times[-1]))
        time_step = float(np.min(np.diff(synthetic.times)))
        return cls(
            knots=_knots(time_range, time_step, config.basis_functions),
            time_range=time_range,
            time_step=time_step,
            scale_in=Scaler.fit(train.x, synthetic.log_x),
            network=mlp(
                train.x.shape[1],
                config.basis_functions * len(synthetic.y_names),
                config.width,
                config.depth,
                config.activation,
                key,
                last_scale=config.output_scale,
            ),
            scale_out=output_scaler(train),
        )

    @property
    def output(self) -> str:
        """The variant which this network is."""
        return "c_spline"

    def basis_values(self, times: jax.Array) -> jax.Array:
        """The basis functions `(n_times, n_basis)` at the times."""
        u = jnp.log1p((times - self.time_range[0]) / self.time_step)
        return jax.vmap(lambda value: _cubic_bsplines(value, jnp.asarray(self.knots)))(u)

    def predict(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The curves `(n_subjects, n_times, n_observables)` of patients `(n_subjects, n_inputs)`.

        Raises:
            RuntimeError: A time lies outside the sampling times (checked when the function runs, also
                under `jax.jit`).
        """
        start, end = self.time_range
        coefficients = jax.vmap(lambda row: self.network(self.scale_in(row)))(x)
        coefficients = coefficients.reshape(len(x), len(self.knots) - 4, -1)
        curves = jnp.einsum("tm,nmk->ntk", self.basis_values(times), coefficients)
        # the basis functions sum to 1, so the output scaling applies to the curve
        curves = self.scale_out.inverse(curves)
        tolerance = 1e-6 * (end - start)
        outside = jnp.any((times < start - tolerance) | (times > end + tolerance))
        message = f"the network predicts only times from {start:g} to {end:g}"
        return eqx.error_if(curves, outside, message)


def _knots(time_range: tuple[float, float], time_step: float, n_basis: int) -> tuple[float, ...]:
    """Knots of `n_basis` cubic B-splines, equally spaced in `u`, the ends repeated four times."""
    end = np.log1p((time_range[1] - time_range[0]) / time_step)
    inner = np.linspace(0.0, end, n_basis - 2)
    return tuple(float(k) for k in np.concatenate([[0.0] * 3, inner, [end] * 3]))


def _cubic_bsplines(u: jax.Array, knots: jax.Array) -> jax.Array:
    """The values of all cubic B-splines of the knots at `u` (Cox-de Boor recursion)."""
    n_basis = len(knots) - 4
    span = jnp.clip(jnp.searchsorted(knots, u, side="right") - 1, 3, n_basis - 1)
    values = jax.nn.one_hot(span, len(knots) - 1)
    for degree in (1, 2, 3):
        left = _ratio(u - knots[: -degree - 1], knots[degree:-1] - knots[: -degree - 1])
        right = _ratio(knots[degree + 1 :] - u, knots[degree + 1 :] - knots[1:-degree])
        values = left * values[:-1] + right * values[1:]
    return values


def _ratio(numerator: jax.Array, denominator: jax.Array) -> jax.Array:
    """`numerator / denominator`, 0 where the knots coincide."""
    nonzero = denominator > 0
    return jnp.where(nonzero, numerator / jnp.where(nonzero, denominator, 1.0), 0.0)


def build(data: DataConfig, learning: LearningConfig, synthetic: SyntheticData) -> TrainedModel:
    """The untrained model of variant C, with the initial weights of the training seed."""
    key = jax.random.PRNGKey(training_seed(data, learning))
    network = Spline.create(synthetic, learning.network, key)
    return TrainedModel(predictor=network, error=error_model(data, learning, network.scale_out.scale))


SPEC = VariantSpec(
    id="c_spline",
    role="surrogate",
    trained=True,
    uses_solver=False,
    can_extrapolate=False,
    config_keys=("network.output_scale", "network.basis_functions"),
    facts=(
        "Spline-Proxy, a multilayer perceptron from the inputs of a patient to the coefficients of a cubic "
        "spline per observable",
        "the ODE is replaced by a smooth curve in the time, whose shape the network sets; no state and no "
        "solver, and no extrapolation beyond the window",
        "a smooth curve (cubic spline) in the time; positivity, mass balance and monotonicity are only "
        "learned and are counted as violations in section 4",
    ),
    build=build,
)
