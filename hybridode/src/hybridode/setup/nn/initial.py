"""The initial value of the ODE of a network: the mean of the training measurements, or the input vector.

D and E solve an initial value problem and the initial value is not trained. The rule is the mean of the
training measurements at the first sampling time, standardized. The exception is an observable which is
part of the input vector (the case sets its initial value itself, as the two populations of
Lotka-Volterra): its initial value is read from there. What decides is a property of the data, the column
of the input vector of each observable (`Panel.initial_columns`), never the variant.
"""

import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.dataset import Panel
from hybridode.setup.scaling import Scaler


def mean_start(train: Panel, scale_out: Scaler) -> np.ndarray:
    """The standardized mean of the training measurements at the first time, per observable."""
    first = np.where(train.mask[:, 0], train.y[:, 0], np.nan)
    mean = np.nanmean(first, axis=0)
    # an observable without a measurement at the first time starts at the mean of all its values
    mean = np.where(np.isnan(mean), scale_out.shift, mean)
    return (mean - scale_out.shift) / scale_out.scale


def start_value(initial: np.ndarray, columns: tuple[int, ...], scale_out: Scaler, x: jax.Array) -> jax.Array:
    """The standardized initial value of the observables of one patient `x`.

    Args:
        initial: The mean rule, `mean_start`.
        columns: For each observable the column of `x` which is its initial value, `-1` where none.
        scale_out: Scaling of the observables.
        x: The inputs of the patient, unscaled.
    """
    start = jnp.asarray(initial)
    if all(column < 0 for column in columns):
        return start
    index = np.asarray(columns)
    from_inputs = (x[np.maximum(index, 0)] - scale_out.shift) / scale_out.scale
    return jnp.where(index >= 0, from_inputs, start)
