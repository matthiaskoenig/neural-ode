"""The verdicts of a report on the claims of the thesis, from the final runs.

Every claim which applies to a variant gets one of three verdicts: `supported` if its measure passes the
threshold of the protocol (`[claims]`), `not supported` if it does not, and `not assessable` where the
measure does not exist (a model which was not timed, data which are fully observed, a case without a
generating model). The verdict is a rule on the mean over the final runs; the number it rests on is shown
beside it. Claims of the hybrid variants F to I are not assessed here, there is no such variant yet.
"""

import math
from dataclasses import dataclass

from hybridode.evaluation.protocol import Protocol
from hybridode.evaluation.uncertainty import MEASUREMENT_PARAMETER
from hybridode.setup.variants import REGISTRY

SUPPORTED, NOT_SUPPORTED, NOT_ASSESSABLE = "supported", "not supported", "not assessable"


@dataclass(frozen=True)
class Claim:
    """One row of the claim matrix of a report.

    Attributes:
        claim: What is claimed.
        questions: The research questions it answers.
        comparator: What it is compared with.
        evidence: The numbers the verdict rests on, as text.
        verdict: `supported`, `not supported` or `not assessable`.
    """

    claim: str
    questions: str
    comparator: str
    evidence: str
    verdict: str


def _mean(summary: dict, path: str) -> float:
    """The mean over the runs of a number of the evaluation, `nan` where there is none."""
    entry = summary["evaluation"].get(path)
    return float("nan") if entry is None else entry["mean"]


def _observable_means(summary: dict, measure: str) -> dict[str, float]:
    """The mean over the runs of a measure on the test patients, for every observable which has it."""
    found = {name: measures.get(measure) for name, measures in summary["observables"].items()}
    return {name: entry["mean"] for name, entry in found.items() if entry and not math.isnan(entry["mean"])}


def _worst(values: dict[str, float]) -> tuple[str, float] | None:
    return max(values.items(), key=lambda item: item[1]) if values else None


def _reproduces(summary: dict, protocol: Protocol) -> Claim:
    claim = "Reproduces the mechanistic system"
    worst = _worst(_observable_means(summary, "nrmse_truth"))
    if worst is None:
        return Claim(claim, "RQ1", "variant A", "no truth to compare with", NOT_ASSESSABLE)
    name, value = worst
    limit = protocol.claims.reproduction_nrmse
    return Claim(
        claim,
        "RQ1",
        "variant A",
        f"largest normalized RMSE against the truth {value:.3g} ({name}), limit {limit:g}",
        SUPPORTED if value <= limit else NOT_SUPPORTED,
    )


def _accelerates(summary: dict) -> Claim:
    claim, comparator = "Accelerates the simulation", "variant A, same device and patients"
    speedup = _mean(summary, "surrogate.speed.speedup")
    if math.isnan(speedup):
        return Claim(claim, "RQ2", comparator, "not timed: the model file was not found", NOT_ASSESSABLE)
    return Claim(
        claim,
        "RQ2",
        comparator,
        f"speed-up of a prediction per patient {speedup:.3g} times (RQ2 benchmark pending)",
        NOT_ASSESSABLE,
    )


def _respects_structure(summary: dict) -> Claim:
    claim, comparator = "Respects the physical structure", "physical constraints"
    share = _mean(summary, "surrogate.violations.share")
    if math.isnan(share):
        return Claim(claim, "RQ1", comparator, "the checks were not run", NOT_ASSESSABLE)
    return Claim(
        claim,
        "RQ1",
        comparator,
        f"share of the test patients with a violation {share:.3g} (negative value, drug before the dose, "
        "falling cumulative amount, mass balance)",
        SUPPORTED if share == 0 else NOT_SUPPORTED,
    )


def _solver_independent(summary: dict, protocol: Protocol) -> Claim:
    """Both checks of Table 5.5: stricter tolerances (`e_num`) and the swap of the solver (`delta`)."""
    claim, comparator = "Independent of the solver", "stricter tolerances and a second solver"
    change = _mean(summary, "solver.numerical_error.max_difference")
    e_num = _mean(summary, "solver.numerical_error.e_num")
    swaps = {
        name: _mean(summary, f"solver.solver_swap.nrmse_truth.{name}.delta")
        for name in summary["observables"]
    }
    swaps = {name: abs(delta) for name, delta in swaps.items() if not math.isnan(delta)}
    if math.isnan(change) or not swaps:
        return Claim(claim, "RQ1", comparator, "the solver checks were not run", NOT_ASSESSABLE)
    limit = protocol.claims.solver_difference
    name, delta = _worst(swaps)
    return Claim(
        claim,
        "RQ1",
        comparator,
        f"largest change of the prediction at stricter tolerances {change:.3g} of the scale (e_num "
        f"{e_num:.3g}); largest change of the error against the truth by the swap of the solver {delta:.3g} "
        f"({name}); limit {limit:g} for both",
        SUPPORTED if change <= limit and delta <= limit else NOT_SUPPORTED,
    )


def _calibrated(summary: dict, protocol: Protocol) -> Claim:
    claim, comparator = "Calibrated uncertainty", "nominal coverage"
    prefix = "uncertainty."
    sources = sorted({path.split(".")[1] for path in summary["evaluation"] if path.startswith(prefix)})
    if not sources:
        return Claim(claim, "RQ1", comparator, "the intervals were not scored", NOT_ASSESSABLE)
    # the deep ensemble, which holds the parameter uncertainty, before the noise of the measurement alone
    source = MEASUREMENT_PARAMETER if MEASUREMENT_PARAMETER in sources else sources[0]
    gaps = {}
    for level in protocol.uncertainty.nominal_levels:
        covered = _mean(summary, f"{prefix}{source}.pooled.coverage.{level:g}")
        if not math.isnan(covered):
            gaps[level] = covered - level
    if not gaps:
        return Claim(claim, "RQ1", comparator, "the intervals were not scored", NOT_ASSESSABLE)
    level, gap = max(gaps.items(), key=lambda item: abs(item[1]))
    limit = protocol.claims.coverage_tolerance
    nll = _mean(summary, f"{prefix}{source}.pooled.nll")
    return Claim(
        claim,
        "RQ1",
        comparator,
        f"source `{source}`: largest gap of the coverage {gap:+.3f} at the level {level:g}, limit {limit:g}; "
        f"pooled NLL {nll:.3g}",
        SUPPORTED if abs(gap) <= limit else NOT_SUPPORTED,
    )


def _recovers(summary: dict, protocol: Protocol) -> Claim:
    claim, comparator = "Recovers the mechanistic parameters", "the generating parameters"
    q, e_kappa = _mean(summary, "recovery.q"), _mean(summary, "recovery.e_kappa")
    if math.isnan(q):
        return Claim(claim, "RQ1", comparator, "no generating parameters", NOT_ASSESSABLE)
    limit = protocol.claims.recovery_q
    return Claim(
        claim,
        "RQ1",
        comparator,
        f"recovery rate Q {q:.3f}, limit {limit:g}; e_kappa {e_kappa:.3g}",
        SUPPORTED if q >= limit else NOT_SUPPORTED,
    )


def _extrapolates(summary: dict, protocol: Protocol) -> Claim:
    claim, comparator = "Extrapolates beyond the sampling window", "its own error inside the window"
    ratios = {}
    inside, beyond = _observable_means(summary, "nrmse_curve"), _observable_means(summary, "nrmse_extrap")
    for name, outside in beyond.items():
        if inside.get(name):
            ratios[name] = outside / inside[name]
    worst = _worst(ratios)
    if worst is None:
        return Claim(claim, "RQ4", comparator, "no extrapolation (a spline has none)", NOT_ASSESSABLE)
    name, ratio = worst
    limit = protocol.claims.extrapolation_ratio
    return Claim(
        claim,
        "RQ4",
        comparator,
        f"largest ratio of the error beyond the window to the error inside {ratio:.3g} ({name}), "
        f"limit {limit:g}",
        SUPPORTED if ratio <= limit else NOT_SUPPORTED,
    )


def _partially_observed(summary: dict, protocol: Protocol, observed: str) -> Claim:
    claim, comparator = "Fits the partially observed output vector", "the measured observables"
    if observed == "full":
        return Claim(claim, "RQ3", comparator, "the data observe the whole state vector", NOT_ASSESSABLE)
    worst = _worst(_observable_means(summary, "nrmse_truth"))
    if worst is None:
        return Claim(claim, "RQ3", comparator, "no truth to compare with", NOT_ASSESSABLE)
    name, value = worst
    limit = protocol.claims.reproduction_nrmse
    return Claim(
        claim,
        "RQ3",
        comparator,
        f"largest normalized RMSE against the truth of a measured observable {value:.3g} ({name}), "
        f"limit {limit:g}",
        SUPPORTED if value <= limit else NOT_SUPPORTED,
    )


def assess(variant: str, summary: dict, protocol: Protocol, observed: str = "full") -> list[Claim]:
    """The claims of Table 5.5 which apply to a variant, with their verdicts.

    Args:
        variant: The variant of the final runs, one of `config.IMPLEMENTED`.
        summary: The summary of the final runs (`evaluation.summary.summarize`).
        protocol: The evaluation protocol, which holds the thresholds.
        observed: `full` or `projected`, from the data file.

    Returns:
        The rows of the claim matrix: for the surrogates B to E the reproduction of A, the speed, the
        physical structure, the solver (D and E), the extrapolation and the partial observation; for all
        variants the calibration; for A the recovery of the parameters.
    """
    spec = REGISTRY[variant]
    if (
        spec.role == "mechanistic"
        and "information.model_parameters" in summary["evaluation"]
        and "information.k" not in summary["evaluation"]
    ):
        return []
    claims = []
    if spec.role == "surrogate":
        claims += [
            _reproduces(summary, protocol),
            _accelerates(summary),
            _respects_structure(summary),
        ]
    if spec.trained and spec.uses_solver:
        claims.append(_solver_independent(summary, protocol))
    claims.append(_calibrated(summary, protocol))
    if spec.role == "mechanistic":
        claims.append(_recovers(summary, protocol))
    claims.append(_extrapolates(summary, protocol))
    claims.append(_partially_observed(summary, protocol, observed))
    return claims
