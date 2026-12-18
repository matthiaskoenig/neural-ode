"""The numerics of a trained model which solves an ODE: its cost and its self-consistency.

The solver is part of the model: a tolerance which is too loose changes what the network learns,
and a too strict one costs time. The check predicts the validation patients twice, with the
tolerances of the model and with a tenth of them, and compares the curves.
"""

import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from hybridode.data.dataset import VALID
from hybridode.setup.load import load


def check_numerics(directory: Path, factor: float = 10.0) -> dict | None:
    """The solver steps and the self-consistency of the model of a run on its validation patients.

    Args:
        directory: A run.
        factor: By how much the tolerances are made stricter for the comparison.

    Returns:
        `None` for a variant without a solver. Else `steps` (mean and largest number of solver
        steps of a patient at the tolerances of the model), `strict_steps` (the same at the
        strict tolerances), `max_difference` (largest difference of the two predictions, in
        units of the scale of the observable) and `difference` (the mean per observable).
    """
    data, _, panel, model = load(directory)
    network = model.network
    if not hasattr(network, "steps"):
        return None
    rtol, atol, max_steps = network.solver
    strict = dataclasses.replace(network, solver=(rtol / factor, atol / factor, round(max_steps * factor)))
    times, x = jnp.asarray(panel.times), jnp.asarray(panel.subset(VALID).x)
    scale = np.asarray(network.scale_out.scale)
    difference = np.abs(np.asarray(network.predict(times, x)) - np.asarray(strict.predict(times, x))) / scale
    steps, strict_steps = np.asarray(network.steps(times, x)), np.asarray(strict.steps(times, x))
    return {
        "rtol": rtol,
        "atol": atol,
        "factor": factor,
        "steps": {"mean": float(steps.mean()), "max": int(steps.max())},
        "strict_steps": {"mean": float(strict_steps.mean()), "max": int(strict_steps.max())},
        "max_difference": float(difference.max()),
        "difference": {name: float(difference[..., k].mean()) for k, name in enumerate(data.observables)},
    }
