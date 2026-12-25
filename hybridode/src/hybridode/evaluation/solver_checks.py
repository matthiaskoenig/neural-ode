"""What the solver of a model costs and how far its numbers can be trusted, and what a prediction costs.

For a model which solves an ODE (the NeuralODE- and LatentODE-Proxy, later the hybrid models) the
error against the data is only part of the story: the solver is part of the model. Three questions are asked
of the trained model, on the patients it is evaluated on:

- how many evaluations of the right-hand side a solve takes, counted while it runs, forward and
  for the gradient (the backward pass is what the training pays);
- how much the prediction changes at a tenth of the tolerances, in units of the scale of the observable: the
  root mean square over all times and patients of the distance of the trajectories (the numerical error
  `e_num`) and the largest distance at one time, and whether the error against the truth
  moves with it: it must not, or the number would depend on the tolerance, not on the model;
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

from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.protocol import Protocol, default_protocol
from hybridode.setup.blocks.metrics import prediction_metrics
from hybridode.setup.blocks.numerics import strict_network
from hybridode.setup.blocks.ode import count_evaluations, use_solver
from hybridode.setup.blocks.weights import count_weights


def _mean_squared_error(network, times: jax.Array, x: jax.Array, y: jax.Array, mask: jax.Array) -> jax.Array:
    """The mean squared error of the measurements which exist, for the gradient of a step."""
    error = jnp.where(mask, network.predict(times, x) - y, 0.0)
    return jnp.sum(error**2) / jnp.maximum(jnp.sum(mask), 1)


def function_evaluations(network, part: SyntheticData, max_patients: int | None = None) -> dict:
    """The evaluations of the right-hand side which a solve takes, forward and for a gradient, per patient.

    Every patient is solved alone, so that the count is his own and not that of the slowest patient of
    a batch. The backward evaluations are those the gradient takes on top of its own forward pass
    (the steps which are recomputed and differentiated).

    Args:
        network: A network which solves an ODE.
        part: The patients, of which the first `max_patients` are counted.
        max_patients: How many patients are counted; by default `counted_patients` of the protocol.

    Returns:
        `patients`, and for `forward` and `backward` the `mean` and `max` over the patients.
    """
    max_patients = default_protocol().solver.counted_patients if max_patients is None else max_patients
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


def solver_checks(
    network, part: SyntheticData, scale: np.ndarray | None = None, protocol: Protocol | None = None
) -> dict:
    """The counted evaluations, the numerical error and the swap of the solver of a trained network.

    Args:
        network: A network which solves an ODE (it has `steps` and `solver`).
        part: The patients to evaluate on.
        scale: The spread of the population per observable which the normalized error relates to.
        protocol: The tolerance factor, the swap solver and the counted patients; by default those of the
            repository.

    Returns:
        `evaluations` (see `function_evaluations`), `numerical_error` (`factor`; `e_num`, the root mean square
        over times and observables of the change of the prediction at the strict tolerances in units of the
        scale, averaged over the patients, and the largest of a patient in `e_num_max_patient`;
        `max_distance`, the largest change of the state vector at one time; `max_difference`, the largest
        change of one observable; the mean per observable in `difference`; and for every observable the
        normalized error against the truth at the run's tolerances and the strict ones, `nrmse_truth` with
        `trained`, `strict` and `delta`, which must stay the same), and `solver_swap` (`solver`, and for
        every observable the normalized error against the truth of the `trained` solver, of the `swapped`
        one and their `delta`).
    """
    settings = (default_protocol() if protocol is None else protocol).solver
    factor = settings.tolerance_factor
    times, x = jnp.asarray(part.times), jnp.asarray(part.x)
    prediction = np.asarray(network.predict(times, x))
    strict = np.asarray(strict_network(network, factor).predict(times, x))
    difference = np.abs(prediction - strict) / np.asarray(network.scale_out.scale)
    # the distance of the whole state vector at a time, in units of the scale: its mean square over the
    # times is the numerical error of a patient, `e_num`
    distance = np.linalg.norm(difference, axis=-1)
    e_num = np.sqrt(np.mean(distance**2, axis=1))
    with use_solver(settings.swap_solver):
        # a function which is traced inside the block solves with the other solver
        swapped = np.asarray(eqx.filter_jit(lambda net: net.predict(times, x))(network))
    trained_error = prediction_metrics(prediction, part, scale=scale)["observables"]
    swapped_error = prediction_metrics(swapped, part, scale=scale)["observables"]
    strict_error = prediction_metrics(strict, part, scale=scale)["observables"]
    return {
        "evaluations": function_evaluations(network, part, settings.counted_patients),
        "numerical_error": {
            "factor": factor,
            "max_difference": float(difference.max()),
            "e_num": float(e_num.mean()),
            "e_num_max_patient": float(e_num.max()),
            "max_distance": float(distance.max()),
            "difference": {name: float(difference[..., k].mean()) for k, name in enumerate(part.y_names)},
            "nrmse_truth": {
                name: {
                    "trained": trained_error[name]["nrmse_truth"],
                    "strict": strict_error[name]["nrmse_truth"],
                    "delta": trained_error[name]["nrmse_truth"] - strict_error[name]["nrmse_truth"],
                }
                for name in part.y_names
            },
        },
        "solver_swap": {
            "solver": settings.swap_solver,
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


def _shortest(function, network, arguments: tuple, repeats: int) -> float:
    """The shortest time of a call after its compilation, which is the one least disturbed by other work."""
    jax.block_until_ready(function(network, *arguments))  # the compilation
    seconds = []
    for _ in range(repeats):
        started = time.perf_counter()
        jax.block_until_ready(function(network, *arguments))
        seconds.append(time.perf_counter() - started)
    return min(seconds)


def predict_seconds_per_patient(network, part: SyntheticData, repeats: int | None = None) -> float:
    """The time of a prediction of the patients, all at once, per patient, after the compilation."""
    repeats = default_protocol().surrogates.speed_repeats if repeats is None else repeats
    times = jnp.asarray(part.times)
    predict = eqx.filter_jit(lambda net, x: net.predict(times, x))
    return _shortest(predict, network, (jnp.asarray(part.x),), repeats) / len(part.x)


def runtime(
    network,
    part: SyntheticData,
    training: SyntheticData,
    batch_size: int,
    repeats: int | None = None,
    *,
    gradient_enabled: bool = True,
) -> dict:
    """The time of a prediction and of a gradient after the compilation, and the peak memory if it is known.

    Args:
        network: A trained network.
        part: The patients which are predicted, all at once.
        training: The training patients, of which the first `batch_size` are one batch for the gradient.
        batch_size: The number of patients of a training batch.
        gradient_enabled: Disable gradient timing for forward-only references.
        repeats: How often each is timed, by default `speed_repeats` of the protocol; the shortest time is
            reported, which is the one least disturbed by other work on the machine.

    Returns:
        `device`, `patients`, `predict_seconds_per_patient`, `batch` (the patients) and
        `gradient_seconds_per_batch` (of the mean squared error; `None` for a model without free
        parameters, which has nothing to differentiate), and `peak_memory_bytes`, which is
        `None` where the device does not report it (the CPU).
    """
    repeats = default_protocol().surrogates.speed_repeats if repeats is None else repeats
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

    device = jax.devices()[0]
    stats = device.memory_stats()
    return {
        "device": device.platform,
        "patients": len(part.x),
        "predict_seconds_per_patient": _shortest(predict, network, (x,), repeats) / len(part.x),
        "batch": len(arrays[0]),
        "gradient_seconds_per_batch": (
            _shortest(gradient, network, arrays, repeats)
            if gradient_enabled and count_weights(network)
            else None
        ),
        "peak_memory_bytes": None if not stats else stats.get("peak_bytes_in_use"),
    }
