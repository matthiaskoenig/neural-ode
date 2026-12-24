"""What the data say about each parameter: the profile likelihood, the Fisher information, the recovery.

The **profile** of a parameter is the lowest cost with that parameter held fixed and all others
re-optimized. A parameter is identifiable if its profile rises above the threshold on both sides of the
optimum; the confidence interval is where it crosses. The threshold is the lowest cost plus half the
quantile of the chi-squared distribution with one degree of freedom (1.92 at 95 %), which is exact if
the cost is the negative log-likelihood of independent normal residuals with unit variance and
approximate otherwise. The **Fisher information** is the local alternative: the curvature of the cost at
the optimum from the Jacobian of the weighted residuals (Gauss-Newton), which the differentiable model
gives without finite differences. Where the data were simulated the true parameters are known, and the
**recovery** compares the estimates with them.
"""

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from hybridode.setup.variants.a_mechanistic import Predictor
from hybridode.tuning.fitting.objective import Objective

CONFIDENCE = 0.95
#: a side of a profile which rises less than this share of the way to the threshold is flat
FLAT = 0.05
#: classification of a parameter, as the report of the fit of the published model words it
IDENTIFIABLE = "identifiable"


def threshold(confidence: float = CONFIDENCE) -> float:
    """The rise of the cost over its minimum which the confidence interval ends at."""
    return float(chi2.ppf(confidence, 1)) / 2


@dataclass(frozen=True)
class Profile:
    """The profile of one parameter.

    Attributes:
        name: The parameter.
        values: Values of the parameter, increasing.
        costs: The lowest cost at each value.
        optimum: Value and cost at the optimum.
        converged: Whether every re-optimization converged.
    """

    name: str
    values: np.ndarray
    costs: np.ndarray
    optimum: tuple[float, float]
    converged: bool


def _crossing(values: np.ndarray, costs: np.ndarray, level: float, log: bool) -> float | None:
    """Where a rising side of a profile first reaches `level`, interpolated on the scale of the parameter."""
    above = np.flatnonzero(costs >= level)
    if not len(above) or above[0] == 0:
        return None
    k = above[0]
    x = np.log10(values) if log else values
    share = (level - costs[k - 1]) / (costs[k] - costs[k - 1])
    point = x[k - 1] + share * (x[k] - x[k - 1])
    return float(10**point if log else point)


def profile(
    objective: Objective, best: np.ndarray, index: int, n_points: int = 15, confidence: float = CONFIDENCE
) -> Profile:
    """The profile of parameter `index`, scanned outwards from the optimum until the threshold is passed.

    Args:
        objective: The cost.
        best: The values of the parameters at the optimum.
        index: The parameter.
        n_points: Most grid points on each side of the optimum; the scan ends earlier at a bound.
        confidence: Level of the confidence interval.
    """
    u_best = objective.to_u(np.asarray(best, dtype=float))
    other = np.arange(len(u_best)) != index
    cost_min = float(objective.cost(u_best))
    level = cost_min + threshold(confidence)
    step = (objective.upper[index] - objective.lower[index]) / (2 * n_points)
    converged = True

    def reoptimize(u0: np.ndarray, fixed: float) -> tuple[float, np.ndarray]:
        nonlocal converged

        if not other.any():
            # the only parameter is fixed: nothing is left to adjust, the cost is that of the point
            u = u0.copy()
            u[index] = fixed
            return float(objective.cost(u)), u

        def fun(v: np.ndarray) -> tuple[float, np.ndarray]:
            u = u0.copy()
            u[other] = v
            u[index] = fixed
            cost, grad = objective.value_and_grad(u)
            return cost, grad[other]

        result = minimize(
            fun,
            u0[other],
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(objective.lower[other], objective.upper[other], strict=True)),
            options={"maxiter": 100},
        )
        converged &= bool(result.success)
        u = u0.copy()
        u[other], u[index] = result.x, fixed
        return float(result.fun), u

    sides = {}
    for direction in (-1.0, 1.0):
        points, costs, u = [], [], u_best.copy()
        for k in range(1, n_points + 1):
            fixed = float(
                np.clip(u_best[index] + direction * k * step, objective.lower[index], objective.upper[index])
            )
            if points and fixed == points[-1]:
                break
            cost, u = reoptimize(u, fixed)
            points.append(fixed)
            costs.append(cost)
            if cost >= level + 0.5 * threshold(confidence):
                break
        sides[direction] = (np.asarray(points), np.asarray(costs))
    u_values = np.concatenate([sides[-1.0][0][::-1], [u_best[index]], sides[1.0][0]])
    costs = np.concatenate([sides[-1.0][1][::-1], [cost_min], sides[1.0][1]])
    values = np.where(objective.log[index], 10.0**u_values, u_values)
    return Profile(
        name=objective.names[index],
        values=values,
        costs=costs,
        optimum=(float(best[index]), cost_min),
        converged=converged,
    )


def classify(prof: Profile, log: bool, confidence: float = CONFIDENCE) -> dict:
    """The confidence interval of a profile and whether the parameter is identifiable.

    A parameter is `identifiable` if the profile reaches the threshold on both sides, `non_identifiable_lower`
    or `non_identifiable_upper` if it does not towards that side, `non_identifiable` if on neither side,
    and `structurally_non_identifiable` if it is flat on both: it rises by less than a twentieth of the way
    to the threshold, which means the other parameters compensate for it.
    """
    value, cost_min = prof.optimum
    level = cost_min + threshold(confidence)
    below = prof.values < value
    lower_side = prof.values[below][::-1], prof.costs[below][::-1]
    upper_side = prof.values[prof.values > value], prof.costs[prof.values > value]
    ci_lower = _crossing(
        np.concatenate([[value], lower_side[0]]), np.concatenate([[cost_min], lower_side[1]]), level, log
    )
    ci_upper = _crossing(
        np.concatenate([[value], upper_side[0]]), np.concatenate([[cost_min], upper_side[1]]), level, log
    )
    flat = [
        len(side[1]) > 0 and (side[1].max() - cost_min) < FLAT * threshold(confidence)
        for side in (lower_side, upper_side)
    ]
    if ci_lower is not None and ci_upper is not None:
        verdict = IDENTIFIABLE
    elif all(flat):
        verdict = "structurally_non_identifiable"
    elif ci_lower is not None:
        verdict = "non_identifiable_upper"
    elif ci_upper is not None:
        verdict = "non_identifiable_lower"
    else:
        verdict = "non_identifiable"
    return {"ci_lower": ci_lower, "ci_upper": ci_upper, "identifiability": verdict}


def profile_table(
    objective: Objective, best: np.ndarray, profiles: list[Profile], units: dict[str, str]
) -> list[dict]:
    """The rows of `identifiability.tsv`: value, bounds, interval, verdict and cost of each parameter."""
    rows = []
    for k, prof in enumerate(profiles):
        parameter = objective.parameters[prof.name]
        rows.append(
            {
                "parameter": prof.name,
                "value": float(best[k]),
                "unit": units.get(prof.name, ""),
                "lower_bound": parameter.lower,
                "upper_bound": parameter.upper,
                **classify(prof, bool(objective.log[k])),
                "n_points": len(prof.values),
                "cost_min": prof.optimum[1],
                "converged": prof.converged,
            }
        )
    return rows


def fisher_covariance(objective: Objective, best: np.ndarray) -> np.ndarray:
    """The covariance of the parameter vector of the optimizer from the Fisher information.

    The information is `J^T J` for the Jacobian `J` of the weighted residuals with respect to the
    vector `u` of the optimizer (log10 of a logarithmic parameter), the covariance its pseudo-inverse. A
    parameter which the data do not determine makes the information singular and its variance large.
    """
    forward = Objective(
        objective.model,
        objective.data,
        replace(objective.settings, adjoint="ForwardMode"),
        objective.parameters,
        kinds=objective.data.kinds,
    )
    u = np.asarray(objective.to_u(np.asarray(best, dtype=float)))
    jacobian = np.asarray(jax.jacfwd(forward.residuals)(u))
    return np.linalg.pinv(jacobian.T @ jacobian)


def fisher_table(objective: Objective, best: np.ndarray) -> list[dict]:
    """The rows of `fisher.tsv`: the standard error of each parameter from the Fisher information.

    The information is `J^T J` for the Jacobian `J` of the weighted residuals with respect to the
    parameter vector of the optimizer, so the standard error is on log10 for a logarithmic parameter. The
    coefficient of variation in percent is that of a log-normal parameter, `se * ln(10) * 100`, and the
    interval is `value * 10 ** (+- 1.96 se)`. A parameter which the data do not determine has an
    information matrix which is singular; its error is large or infinite.
    """
    covariance = fisher_covariance(objective, best)
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.diag(covariance))
    z = float(np.sqrt(chi2.ppf(CONFIDENCE, 1)))
    rows = []
    for k, name in enumerate(objective.names):
        log = bool(objective.log[k])
        value = float(best[k])
        half = z * se[k]
        rows.append(
            {
                "parameter": name,
                "value": value,
                "se": float(se[k]),
                "cv": float(se[k] * np.log(10) * 100) if log else float(100 * se[k] / abs(value)),
                "ci_lower": value * 10 ** (-half) if log else value - half,
                "ci_upper": value * 10**half if log else value + half,
            }
        )
    return rows


def recovery_table(
    objective: Objective, best: np.ndarray, truth: np.ndarray, fisher: list[dict]
) -> list[dict]:
    """The estimate of each parameter against the value which generated the data, with the log error.

    `error` is the logarithmic error `(ln estimate - ln truth)` of a positive parameter, the quantity the
    evaluation protocol sums over the parameters.
    """
    rows = []
    for k, name in enumerate(objective.names):
        estimate, true = float(best[k]), float(truth[k])
        rows.append(
            {
                "parameter": name,
                "truth": true,
                "estimate": estimate,
                "ci_lower": fisher[k]["ci_lower"],
                "ci_upper": fisher[k]["ci_upper"],
                "error": float(np.log(estimate) - np.log(true))
                if estimate > 0 and true > 0
                else float("nan"),
            }
        )
    return rows


def write_table(path: Path, rows: list[dict]) -> None:
    """Writes rows as a tab separated file; an empty value is an empty field."""
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: ("" if v is None else v) for k, v in row.items()} for row in rows)


__all__ = [
    "Predictor",
    "classify",
    "fisher_covariance",
    "fisher_table",
    "profile",
    "profile_table",
    "recovery_table",
    "threshold",
    "write_table",
]
