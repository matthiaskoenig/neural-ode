"""Comparing a model which solves an ODE with itself at other solver settings.

The solver is part of such a model: a tolerance which is too loose changes what the network learns, and a
too strict one costs time. Both the tuning (the numerics of a trial) and the evaluation (the numerical
error of the reported model) compare a model with the same model at a stricter tolerance, which is done here.
"""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def strict_network(network: Any, factor: float = 10.0) -> Any:
    """The same network with the tolerances of its solver divided by `factor` and room for more steps."""
    rtol, atol, max_steps = network.solver
    return dataclasses.replace(network, solver=(rtol / factor, atol / factor, round(max_steps * factor)))


def scaled_difference(first: Any, second: Any, times: jax.Array, x: jax.Array) -> np.ndarray:
    """The absolute difference of the predictions of two networks, in units of the scale of the observables.

    Returns:
        `(n_subjects, n_times, n_observables)`.
    """
    x = jnp.asarray(x)
    scale = np.asarray(first.scale_out.scale)
    return np.abs(np.asarray(first.predict(times, x)) - np.asarray(second.predict(times, x))) / scale
