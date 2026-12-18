"""What the solver of a model costs and how far its numbers can be trusted, and what a prediction costs.

For a model which solves an ODE (the NeuralODE- and LatentODE-Surrogate, later the hybrid models) the
error against the data is only part of the story: the solver is part of the model. Three questions are asked
of the trained model, on the patients it is evaluated on:

- how many evaluations of the right-hand side a solve takes, counted while it runs, forward and
  for the gradient (the backward pass is what the training pays);
- how much the prediction changes at a tenth of the tolerances, in units of the scale of the observable: if
  the reported error moved by that much the number would depend on the tolerance, not on the model;
- how much the error changes if the trained model is solved by another solver of the same order
  (`delta = trained - swapped`, in the normalized error against the truth): a model which has learned to
  compensate the errors of its own solver loses accuracy with another.

The cost of a prediction, which every model has, is its time per patient after the compilation and, where the
device reports it, the peak memory; and the time of the gradient of one batch, which is what a training
step costs without the optimizer.
"""

import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.dataset import Panel
from hybridode.setup.numerics import scaled_difference, strict_network
from hybridode.setup.ode import count_evaluations, use_solver
from hybridode.shared.metrics import panel_metrics

#: the solver the trained model is evaluated with for the swap, of the same order as the one of the training
SWAP_SOLVER = "dopri5"

#: how many patients are solved one at a time to count the evaluations
COUNTED_PATIENTS = 8


def _mean_squared_error(network, times: jax.Array, x: jax.Array, y: jax.Array, mask: jax.Array) -> jax.Array:
    """The mean squared error of the measurements which exist, for the gradient of a step."""
    error = jnp.where(mask, network.predict(times, x) - y, 0.0)
    return jnp.sum(error**2) / jnp.maximum(jnp.sum(mask), 1)


def function_evaluations(network, part: Panel, max_patients: int = COUNTED_PATIENTS) -> dict:
    """The evaluations of the right-hand side which a solve takes, forward and for a gradient, per patient.

    Every patient is solved alone, so that the count is his own and not that of the slowest patient of
    a batch. The backward evaluations are those the gradient takes on top of its own forward pass
    (the steps which are recomputed and differentiated).

    Args:
        network: A network which solves an ODE.
        part: The patients, of which the first `max_patients` are counted.
        max_patients: How many patients are counted.

    Returns:
        `patients`, and for `forward` and `backward` the `mean` and `max` over the patients.
    """
    rows = range(min(max_patients, len(part.x)))
    times = jnp.asarray(part.times)
    forward, backward = [], []
    for row in rows:
        x, y, mask = (jnp.asarray(array[row : row + 1]) for array in (part.x, part.y, part.mask))
        y = jnp.where(mask, y, 0.0)
        with count_evaluations() as counter:
            eqx.filter_jit(lambda net, x=x: net.predict(times, x))(network).block_until_ready()
        forward.append(counter.calls)
        gradient = eqx.filter_grad(
            lambda net, x=x, y=y, mask=mask: _mean_squared_error(net, times, x, y, mask)
        )
        with count_evaluations() as counter:
            jax.block_until_ready(eqx.filter_jit(gradient)(network))
        backward.append(counter.calls - forward[-1])
    return {
        "patients": len(forward),
        "forward": {"mean": float(np.mean(forward)), "max": int(np.max(forward))},
        "backward": {"mean": float(np.mean(backward)), "max": int(np.max(backward))},
    }


def solver_checks(network, part: Panel, scale: np.ndarray | None = None, factor: float = 10.0) -> dict:
    """The counted evaluations, the numerical error and the swap of the solver of a trained network.

    Args:
        network: A network which solves an ODE (it has `steps` and `solver`).
        part: The patients to evaluate on.
        scale: The spread of the population per observable which the normalized error relates to.
        factor: By how much the tolerances are made stricter for the numerical error.

    Returns:
        `evaluations` (see `function_evaluations`), `numerical_error` (`factor`, the largest `max_difference`
        of the prediction at the strict tolerances in units of the scale of the observables, and the mean per
        observable in `difference`), and `solver_swap` (`solver`, and for every observable the normalized
        error against the truth of the `trained` solver, of the `swapped` one and their `delta`).
    """
    times, x = jnp.asarray(part.times), jnp.asarray(part.x)
    difference = scaled_difference(network, strict_network(network, factor), times, x)
    prediction = np.asarray(network.predict(times, x))
    with use_solver(SWAP_SOLVER):
        # a function which is traced inside the block solves with the other solver
        swapped = np.asarray(eqx.filter_jit(lambda net: net.predict(times, x))(network))
    trained_error = panel_metrics(prediction, part, scale=scale)["observables"]
    swapped_error = panel_metrics(swapped, part, scale=scale)["observables"]
    return {
        "evaluations": function_evaluations(network, part),
        "numerical_error": {
            "factor": factor,
            "max_difference": float(difference.max()),
            "difference": {name: float(difference[..., k].mean()) for k, name in enumerate(part.y_names)},
        },
        "solver_swap": {
            "solver": SWAP_SOLVER,
            "nrmse_truth": {
                name: {
                    "trained": trained_error[name]["nrmse_truth"],
                    "swapped": swapped_error[name]["nrmse_truth"],
                    "delta": trained_error[name]["nrmse_truth"] - swapped_error[name]["nrmse_truth"],
                }
                for name in part.y_names
            },
        },
    }


def runtime(network, part: Panel, training: Panel, batch_size: int, repeats: int = 3) -> dict:
    """The time of a prediction and of a gradient after the compilation, and the peak memory if it is known.

    Args:
        network: A trained network.
        part: The patients which are predicted, all at once.
        training: The training patients, of which the first `batch_size` are one batch for the gradient.
        batch_size: The number of patients of a training batch.
        repeats: How often each is timed; the shortest time is reported, which is the one least disturbed
            by other work on the machine.

    Returns:
        `device`, `patients`, `predict_seconds_per_patient`, `batch` (the patients) and
        `gradient_seconds_per_batch` (of the mean squared error), and `peak_memory_bytes`, which is
        `None` where the device does not report it (the CPU).
    """
    times = jnp.asarray(part.times)
    predict = eqx.filter_jit(lambda net, x: net.predict(times, x))
    x = jnp.asarray(part.x)
    rows = slice(0, batch_size)
    arrays = tuple(
        jnp.asarray(array)
        for array in (
            training.x[rows],
            np.where(training.mask[rows], training.y[rows], 0.0),
            training.mask[rows],
        )
    )
    gradient = eqx.filter_jit(
        eqx.filter_grad(lambda net, x, y, mask: _mean_squared_error(net, times, x, y, mask))
    )

    def best(function, *arguments) -> float:
        jax.block_until_ready(function(network, *arguments))  # the compilation
        seconds = []
        for _ in range(repeats):
            started = time.perf_counter()
            jax.block_until_ready(function(network, *arguments))
            seconds.append(time.perf_counter() - started)
        return min(seconds)

    device = jax.devices()[0]
    stats = device.memory_stats()
    return {
        "device": device.platform,
        "patients": len(part.x),
        "predict_seconds_per_patient": best(predict, x) / len(part.x),
        "batch": len(arrays[0]),
        "gradient_seconds_per_batch": best(gradient, *arrays),
        "peak_memory_bytes": None if not stats else stats.get("peak_bytes_in_use"),
    }
