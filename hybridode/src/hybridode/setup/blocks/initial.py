"""The initial value of the ODE of a network and the inputs of its right-hand side (variants D and E).

D and E solve an initial value problem and the initial value is not trained. It is known: the observables
whose initial value varies between the trajectories are read from the inputs `x` (the initial value of a
trajectory is part of its specification, 02-model_setup.md 1.2); the others have one reference value.

* In the full-state regime (the whole vector `(u, w)` is observed) the reference value is the exact initial
  value of the simulation, the mean of `SyntheticData.u0` over the training trajectories, which does not
  depend on the noise of the measurements.
* In a projection to a measurement vector `y` (03-model_data.md 1.3.1) it is the mean of the training
  measurements at the first time, as the exact initial state of a quantity which is not measured is not
  known to the model.

The right-hand side does not take the initial value as an input: it sees the state and the varying
parameters. An initial value of the inputs which is no observable (a masked dose such as `Agut` of the
projection, or `PODOSE_api` of the clinical observables) enters it as well, because nothing else tells the
ODE about it. What decides is a property of the data (`SyntheticData`), never the variant.
"""

import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.dataset import SyntheticData
from hybridode.setup.blocks.scaling import Scaler


def initial_columns(synthetic: SyntheticData) -> tuple[int, ...]:
    """For each observable the column of `x` which is its initial value, `-1` where there is none.

    An observable and a varying initial value of the same name are the same quantity: the initial value of
    that observable. The parameters are never an initial value.
    """
    initial = synthetic.initial_names
    return tuple(initial.index(name) if name in initial else -1 for name in synthetic.y_names)


def field_columns(synthetic: SyntheticData) -> tuple[int, ...]:
    """The columns of `x` which are inputs of the right-hand side.

    The varying parameters, and the varying initial values which are no observable: the others are the
    start of the ODE and no input of its vector field.
    """
    return tuple(
        column
        for column, name in enumerate(synthetic.x_names)
        if column >= synthetic.n_initial or name not in synthetic.y_names
    )


def reference_start(train: SyntheticData, scale_out: Scaler) -> np.ndarray:
    """The standardized initial value of the observables which are not read from the inputs.

    The exact initial values of the training trajectories where the whole vector is observed, else the mean
    of their measurements at the first time. An observable without a measurement at the first time starts
    at the mean of all its values.
    """
    if train.y_names == train.u0_names:
        mean = train.u0.mean(axis=0)
    else:
        first = np.where(train.mask[:, 0], train.y[:, 0], np.nan)
        mean = np.nanmean(first, axis=0)
        mean = np.where(np.isnan(mean), scale_out.shift, mean)
    return (mean - scale_out.shift) / scale_out.scale


def start_value(initial: np.ndarray, columns: tuple[int, ...], scale_out: Scaler, x: jax.Array) -> jax.Array:
    """The standardized initial value of the observables of one patient `x`.

    Args:
        initial: The reference value, `reference_start`.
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
