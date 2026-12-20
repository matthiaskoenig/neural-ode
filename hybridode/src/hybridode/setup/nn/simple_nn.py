"""The network of the SimpleNN-Surrogate: a patient to the observables.

It serves two variants with the same hidden layers: B (`b_simple_nn`) maps a time
and the inputs of a patient to the observables at that time, and C (`c_spline`)
maps the inputs to the coefficients of a cubic spline per observable, which gives
the observables at any time within the data. (A third form, which mapped the
inputs to the values at the sampling times, was removed: it was the worst form on
every observable.)
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.dataset import Panel
from hybridode.setup.config import ConfigError, NetworkConfig
from hybridode.setup.mlp import mlp
from hybridode.setup.scaling import Scaler

#: the variants which this network is: B predicts at a time, C a spline over the time
VARIANTS = ("b_simple_nn", "c_spline")


class SimpleNN(eqx.Module):
    """Maps the inputs of a patient (and a time) to all observables.

    In variant B the time is an input. It enters twice, linear and as
    `log1p(time / time_step)`, because a time course changes fast after the dose
    and slowly later. In variant C the network has one output per
    basis function and observable: the curve is the sum of the basis functions
    weighted with these coefficients, smooth by construction. The basis functions
    are cubic B-splines in `u = log1p((time - start) / time_step)` with equally
    spaced knots, so they are dense early.

    Attributes:
        knots: The knots of the splines in `u` (variant C), else `None`.
        time_range: The first and the last sampling time (variant C), else `None`.
        time_step: The smallest sampling interval, the unit of the logarithmic time.
        scale_in: Scaling of the features: the two time features (variant B
            only) and the inputs of the patient.
        network: The multilayer perceptron on the scaled features.
        scale_out: Scaling of the observables; the network predicts scaled values.
    """

    # static: not part of the saved weights
    knots: tuple[float, ...] | None = eqx.field(static=True)
    time_range: tuple[float, float] | None = eqx.field(static=True)
    time_step: float
    scale_in: Scaler
    network: eqx.nn.MLP
    scale_out: Scaler

    @classmethod
    def create(
        cls, panel: Panel, config: NetworkConfig, key: jax.Array, variant: str = "b_simple_nn"
    ) -> "SimpleNN":
        """A network with random weights, scaled to the training patients of the panel.

        Raises:
            ConfigError: The variant is not B (`b_simple_nn`) or C (`c_spline`).
        """
        train = panel.subset("train")
        if variant not in VARIANTS:
            raise ConfigError(f"the SimpleNN is one of the variants {VARIANTS}, not {variant!r}")
        knots, time_range = None, None
        time_step = float(np.min(np.diff(panel.times)))
        if variant == "c_spline":
            time_range = (float(panel.times[0]), float(panel.times[-1]))
            knots = _knots(time_range, time_step, config.basis_functions)
            features, log = train.x, panel.log_x
            n_out = config.basis_functions * len(panel.y_names)
        else:
            features = np.concatenate(
                [
                    np.tile(_time_features(panel.times, time_step), (len(train.x), 1)),
                    np.repeat(train.x, len(panel.times), axis=0),
                ],
                axis=1,
            )
            log = (False, False, *panel.log_x)
            n_out = len(panel.y_names)
        return cls(
            knots=knots,
            time_range=time_range,
            time_step=time_step,
            scale_in=Scaler.fit(features, log),
            network=mlp(
                features.shape[1],
                n_out,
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
        """The variant which this network is, `b_simple_nn` or `c_spline`."""
        return "b_simple_nn" if self.knots is None else "c_spline"

    def __call__(self, time: jax.Array, x: jax.Array) -> jax.Array:
        """Variant B: the observables `(n_observables,)` of a patient with the inputs `x` at one time."""
        features = jnp.concatenate([jnp.stack([time, jnp.log1p(time / self.time_step)]), x])
        return self.scale_out.inverse(self.network(self.scale_in(features)))

    def predict(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The time courses `(n_subjects, n_times, n_observables)` of patients `(n_subjects, n_inputs)`.

        Raises:
            RuntimeError: variant C: a time lies outside the sampling times
                (checked when the function runs, also under `jax.jit`).
        """
        if self.knots is not None:
            return self._spline(times, x)
        return jax.vmap(lambda row: jax.vmap(lambda time: self(time, row))(times))(x)

    def basis_values(self, times: jax.Array) -> jax.Array:
        """Variant C: the basis functions `(n_times, n_basis)` at the times."""
        u = jnp.log1p((times - self.time_range[0]) / self.time_step)
        return jax.vmap(lambda value: _cubic_bsplines(value, jnp.asarray(self.knots)))(u)

    def _spline(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """Variant C: the curves of the patients at the times."""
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


def _time_features(times: np.ndarray, time_step: float) -> np.ndarray:
    return np.stack([times, np.log1p(times / time_step)], axis=1)


def output_scaler(train: Panel) -> Scaler:
    """Mean and standard deviation of the measurements which exist, per observable."""
    values = np.where(train.mask, train.y, np.nan).reshape(-1, len(train.y_names))
    scale = np.nanstd(values, axis=0)
    return Scaler(
        log=np.zeros(values.shape[1], dtype=bool),
        shift=np.nanmean(values, axis=0),
        scale=np.where(scale > 0, scale, 1.0),
    )
