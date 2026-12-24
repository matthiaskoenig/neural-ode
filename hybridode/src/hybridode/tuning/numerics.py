"""The numerics of a trained model which solves an ODE: its cost and its self-consistency.

The solver is part of the model: a tolerance which is too loose changes what the network learns,
and a too strict one costs time. The check predicts the validation patients twice, with the
tolerances of the model and with a tenth of them, and compares the curves.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from hybridode.data.dataset import VALID
from hybridode.setup.blocks.numerics import scaled_difference, strict_network
from hybridode.setup.io.load import load
from hybridode.setup.variants import REGISTRY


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
    data, _, synthetic, model = load(directory)
    network = model.predictor
    spec = REGISTRY[network.output]
    if not (spec.trained and spec.uses_solver):
        return None
    rtol, atol, _ = network.solver
    strict = strict_network(network, factor)
    times, x = jnp.asarray(synthetic.times), jnp.asarray(synthetic.subset(VALID).x)
    difference = scaled_difference(network, strict, times, x)
    steps, strict_steps = np.asarray(network.steps(times, x)), np.asarray(strict.steps(times, x))
    return {
        "rtol": rtol,
        "atol": atol,
        "factor": factor,
        "steps": {"mean": float(steps.mean()), "max": int(steps.max())},
        "strict_steps": {"mean": float(strict_steps.mean()), "max": int(strict_steps.max())},
        "max_difference": float(difference.max()),
        "difference": {name: float(difference[..., k].mean()) for k, name in enumerate(data.measured_names)},
    }
