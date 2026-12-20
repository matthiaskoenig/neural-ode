"""The fit of the stages in order, and the model validation which decides on its result.

A **fit strategy** is `sequential` (the stages of the published fit, each with the estimates of the
earlier ones) or `global` (every parameter against every curve at once); `data.config.FIT_STRATEGIES`.
**Model validation** is the classical step after a fit: the fitted model is simulated on the validation
curves, which did not enter the cost, and the weighted error there decides whether the fit is accepted and
which strategy holds. It never decides anything which the test part reports again.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sbml2jax.model import JaxModel, SolverSettings

from hybridode.data.fitdata import FitData
from hybridode.mechanistic.objective import Objective
from hybridode.mechanistic.optimize import fit
from hybridode.mechanistic.predict import Predictor
from hybridode.mechanistic.stages import Stage
from hybridode.shared.fit_metrics import COST_KINDS, residuals

#: the fit is accepted if its weighted error on the validation curves is at most this many times that on the
#: training curves
MAX_RATIO = 2.0

#: the kind of the curves on which the fit is validated
VALIDATION = "validation"


@dataclass(frozen=True)
class Validation:
    """The decision of the model validation about one fit.

    Attributes:
        strategy: The strategy which was fitted.
        training: Root of the mean squared weighted residual of the training points (`RMSE_w`).
        validation: The same on the validation points, `nan` if there are none.
        n_validation: Number of validation points.
        ratio: `validation / training`.
        max_ratio: The largest ratio which is accepted.
        accepted: Whether the fit is accepted: there are validation points, and the ratio is within the limit.
    """

    strategy: str
    training: float
    validation: float
    n_validation: int
    ratio: float
    max_ratio: float
    accepted: bool


def fit_stages(
    model: JaxModel,
    stages: list[Stage],
    settings: SolverSettings,
    n_starts: int,
    max_iterations: int,
    seed: int = 0,
) -> list[SimpleNamespace]:
    """Fits the stages in order, each with the estimates of the earlier ones in the model.

    Args:
        model: The model with the values of every input which is not fitted.
        stages: The stages, in the order of the fit.
        settings: The solver settings.
        n_starts: Starting points of the multistart of each stage.
        max_iterations: Iterations of one start at most.
        seed: Seed of the random starting points.

    Returns:
        One entry per stage with `stage`, `objective`, `result`, `best` (the estimates), `prediction`
        (of every point of the stage, also those which are not in the cost) and `model` (the model the
        stage was fitted with, so with the estimates of the earlier stages).
    """
    fits = []
    fitted = model
    for stage in stages:
        objective = Objective(fitted, stage.data, settings, stage.parameters)
        result = fit(objective, n_starts=n_starts, seed=seed, max_iterations=max_iterations)
        best = result.best.theta
        prediction = np.asarray(Predictor(fitted, stage.data, settings, objective.names)(best))
        fits.append(
            SimpleNamespace(
                stage=stage,
                objective=objective,
                result=result,
                best=best,
                prediction=prediction,
                model=fitted,
            )
        )
        fitted = fitted.with_inputs(dict(zip(objective.names, best, strict=True)))
    return fits


def final_model(fits: list[SimpleNamespace]) -> JaxModel:
    """The model with the estimates of every stage of a fit."""
    last = fits[-1]
    return last.model.with_inputs(dict(zip(last.objective.names, last.best, strict=True)))


def weighted_error(data: FitData, prediction: np.ndarray, kind: str) -> tuple[float, int]:
    """Root of the mean squared weighted residual of the points of one kind, and their count."""
    weighted = residuals(data, prediction).weighted[data.kind_points(kind)]
    count = int(np.isfinite(weighted).sum())
    return (float(np.sqrt(np.nansum(weighted**2) / count)) if count else float("nan")), count


def validate(
    model: JaxModel,
    data: FitData,
    settings: SolverSettings,
    strategy: str,
    max_ratio: float = MAX_RATIO,
) -> Validation:
    """The decision on one fit: its error on the validation curves against that on the training curves.

    Every strategy is judged by the model with all its estimates on the same points, whatever its stages
    were, so the errors of two strategies are comparable.

    Args:
        model: The model with the estimates of every stage (`final_model`).
        data: All the points of the fit, those of every stage together.
        settings: The solver settings.
        strategy: The strategy which was fitted.
        max_ratio: The largest accepted ratio of the validation error to the training error.
    """
    prediction = np.asarray(Predictor(model, data, settings)())
    training, _ = weighted_error(data, prediction, COST_KINDS[0])
    validation, n_validation = weighted_error(data, prediction, VALIDATION)
    ratio = validation / training if training > 0 else float("nan")
    accepted = bool(n_validation and np.isfinite(ratio) and ratio <= max_ratio)
    return Validation(strategy, training, validation, n_validation, ratio, max_ratio, accepted)


def write_validation(path: Path, decisions: list[Validation], holds: Validation) -> None:
    """Records the decision: the fits which were compared with their errors and the one which holds.

    Args:
        path: The `validation.json` to write.
        decisions: One decision per fitted strategy.
        holds: The decision of `choose`.
    """
    record = {
        "decisions": [asdict(d) for d in decisions],
        "holds": holds.strategy,
        "accepted": holds.accepted,
    }
    Path(path).write_text(json.dumps(record, indent=2, allow_nan=True) + "\n", encoding="utf-8")


def choose(decisions: list[Validation]) -> Validation:
    """The accepted fit with the lowest error on the validation curves, which names the strategy which holds.

    If none is accepted, the one with the lowest validation error is returned with `accepted` False, so
    the caller sees that no fit holds.
    """
    pool = [d for d in decisions if d.accepted] or [d for d in decisions if np.isfinite(d.validation)]
    if not pool:
        return decisions[0]
    return min(pool, key=lambda d: d.validation)
