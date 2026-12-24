"""The multistart fit: several optimizations from different starting points, and what they found.

Every run is a bounded L-BFGS-B on the log10 (or the value) of the parameters, with the gradient from the
differentiable model. The first run starts at the values of the configuration, the others at random
points between the bounds. That the best runs end at the same cost is the evidence that the global optimum
was found, which the waterfall figure shows. The fit of the published model used differential evolution,
which needs no gradient and some tens of thousands of simulations; the gradient is what lets a few
hundred do.
"""

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from hybridode.tuning.fitting.objective import Objective


@dataclass(frozen=True)
class Run:
    """One optimization.

    Attributes:
        success: Whether the optimizer reports convergence.
        duration: Seconds.
        cost: The final cost.
        theta: The final values of the parameters.
        theta0: The values it started from.
        message: What the optimizer says.
        trace: The cost after each iteration.
    """

    success: bool
    duration: float
    cost: float
    theta: np.ndarray
    theta0: np.ndarray
    message: str
    trace: tuple[float, ...] = field(default=())


@dataclass(frozen=True)
class FitResult:
    """The runs of a fit; `best` is the one with the lowest cost."""

    names: tuple[str, ...]
    runs: tuple[Run, ...]

    @property
    def best(self) -> Run:
        """The run with the lowest cost."""
        return min(self.runs, key=lambda run: run.cost)

    def write(self, path: Path) -> None:
        """Writes `optimization_result.tsv` like the fit report: a row per run, final and start values."""
        header = [
            "run",
            "success",
            "duration",
            "cost",
            *self.names,
            "message",
            *(f"x0.{n}" for n in self.names),
        ]
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            for number, run in enumerate(self.runs):
                writer.writerow(
                    [number, run.success, run.duration, run.cost, *run.theta, run.message, *run.theta0]
                )


def starting_points(objective: Objective, n_starts: int, seed: int) -> np.ndarray:
    """The starting vectors: the configured start first, then random ones between the bounds."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(objective.lower, objective.upper, size=(n_starts, len(objective.names)))
    configured = [p.start for p in objective.parameters.values()]
    if all(start is not None for start in configured):
        points[0] = objective.to_u(np.asarray(configured, dtype=float))
    return points


def _recorder(trace: list[float]):
    """A callback which appends the cost of every iteration; scipy needs the one argument of this name."""

    def record(intermediate_result) -> None:
        trace.append(float(intermediate_result.fun))

    return record


def fit(objective: Objective, n_starts: int = 8, seed: int = 0, max_iterations: int = 200) -> FitResult:
    """Optimizes the parameters from `n_starts` starting points.

    Args:
        objective: The cost and its gradient.
        n_starts: Number of runs.
        seed: Seed of the random starting points.
        max_iterations: Iterations of one run at most.

    Returns:
        All runs, in the order they were made.
    """
    runs = []
    for u0 in starting_points(objective, n_starts, seed):
        trace: list[float] = []

        record = _recorder(trace)

        started = time.perf_counter()
        result = minimize(
            objective.value_and_grad,
            u0,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(objective.lower, objective.upper, strict=True)),
            callback=record,
            options={"maxiter": max_iterations},
        )
        runs.append(
            Run(
                success=bool(result.success),
                duration=time.perf_counter() - started,
                cost=float(result.fun),
                theta=np.asarray(objective.to_theta(result.x)),
                theta0=np.asarray(objective.to_theta(u0)),
                message=str(result.message),
                trace=tuple(trace),
            )
        )
    return FitResult(names=objective.names, runs=tuple(runs))
