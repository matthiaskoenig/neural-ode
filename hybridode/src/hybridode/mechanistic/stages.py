"""The fits of a published model in stages, and the check that we simulate the model of its authors.

The published fit of the apixaban model adjusts its pharmacokinetic parameters to the concentration data
(`PK`) and then, with those fixed, its pharmacodynamic parameters to the effect data (`PD`). A stage is one
such fit: the data of one fit of the studies and the parameters (`FitParameter.stage`) which it adjusts.
The stages are fitted in order, and a later one simulates with the estimates of the earlier ones.

That is the `sequential` strategy. The `global` strategy fits every parameter to every curve at once and
ignores `stage`; which of the two holds is decided on the validation part (`mechanistic/strategy.py`).
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sbml2jax.model import JaxModel, SolverSettings

from hybridode.data.config import FIT_STRATEGIES, FitParameter
from hybridode.data.fitdata import ALL, FitData, from_studies
from hybridode.data.studies import StudyData
from hybridode.mechanistic.predict import Predictor
from hybridode.shared.fit_metrics import COST_KINDS, objective

#: name of the stage of parameters which no stage names, fitted to all measurements at once
ALL_STAGE = "all"


@dataclass(frozen=True)
class Stage:
    """One fit: its data and the parameters it adjusts.

    Attributes:
        name: `PK`, `PD` or `all`.
        data: The measurements of the fit.
        parameters: The adjusted inputs of the model with their bounds.
    """

    name: str
    data: FitData
    parameters: dict[str, FitParameter]


def stages_of_studies(
    studies: StudyData,
    parameters: dict[str, FitParameter],
    states: tuple[str, ...] = (),
    name: str | None = None,
    strategy: str = "sequential",
) -> tuple[list[Stage], list[str]]:
    """The stages of a fit to published studies.

    With the `sequential` strategy, parameters without a `stage` are fitted together to all the
    measurements. Otherwise there is one stage for each name in order of first appearance, with the
    measurements of the fit of that name; a stage without a curve which enters the cost is left out. With
    the `global` strategy there is one stage with every parameter and every measurement, whatever `stage`
    says.

    Args:
        studies: The measurements and the conditions of the groups.
        parameters: The adjusted inputs of the model with their bounds and stages.
        states: Ids of the states of the model, which are set at the start (`from_studies`).
        name: Name of the data.
        strategy: `sequential` or `global`.

    Returns:
        The stages which can be fitted, and the names of those left out for want of training curves.

    Raises:
        ValueError: The strategy is unknown, or with `sequential` some parameters have a stage and some
            have none.
    """
    if strategy not in FIT_STRATEGIES:
        raise ValueError(f"the strategy is one of {FIT_STRATEGIES}, not {strategy!r}")
    names = list(dict.fromkeys(p.stage for p in parameters.values()))
    if strategy == "sequential" and len(names) > 1 and "" in names:
        raise ValueError("either every fitted parameter names its stage or none does")
    if strategy == "global" or names == [""] or not names:
        fits = {ALL_STAGE: (studies, parameters)}
    else:
        fits = {
            stage: (
                studies.select(fit=stage),
                {key: p for key, p in parameters.items() if p.stage == stage},
            )
            for stage in names
        }
    stages, skipped = [], []
    for stage, (selected, chosen) in fits.items():
        data = from_studies(selected, states=states, name=name) if len(selected) else None
        if data is None or not len(data.of_kinds(*COST_KINDS, ALL)):
            skipped.append(stage)
            continue
        stages.append(Stage(stage, data, chosen))
    return stages, skipped


def stages_of_panel(
    data: FitData,
    parameters: dict[str, FitParameter],
    fits: dict[str, str],
    strategy: str = "sequential",
) -> tuple[list[Stage], list[str]]:
    """The stages of a fit to the simulated patients of a panel.

    The stages are those of `stage` in `parameters`, as for studies. A stage fits the curves of the
    observables which name it in `fits` (`Observable.fit`): the effect to the second stage, the
    concentration to the first, as the published fit does. If no observable names a fit, every stage
    fits all curves. With the `global` strategy, or if no parameter names a stage, there is one stage
    with every parameter and every curve.

    Args:
        data: The simulated measurements of the panel.
        parameters: The adjusted inputs of the model with their bounds and stages.
        fits: The fit which each observable belongs to, by observable id; an empty text is none.
        strategy: `sequential` or `global`.

    Returns:
        The stages which can be fitted, and the names of those left out for want of training curves.

    Raises:
        ValueError: The strategy is unknown, some parameters have a stage and some have none, or an
            observable names a fit which no parameter names.
    """
    if strategy not in FIT_STRATEGIES:
        raise ValueError(f"the strategy is one of {FIT_STRATEGIES}, not {strategy!r}")
    names = list(dict.fromkeys(p.stage for p in parameters.values()))
    if strategy == "sequential" and len(names) > 1 and "" in names:
        raise ValueError("either every fitted parameter names its stage or none does")
    if strategy == "global" or names == [""] or not names:
        return [Stage(ALL_STAGE, data, parameters)], []
    named = {fit for fit in fits.values() if fit}
    if named - set(names):
        unknown = sorted(named - set(names))
        raise ValueError(f"the observables name the fits {unknown} which no parameter names")
    stages, skipped = [], []
    for stage in names:
        chosen = [o for o in data.observables if fits.get(o) == stage] if named else list(data.observables)
        selected = data.of_observables(*chosen) if chosen else None
        if selected is None or not len(selected.of_kinds(*COST_KINDS, ALL)):
            skipped.append(stage)
            continue
        stages.append(Stage(stage, selected, {k: p for k, p in parameters.items() if p.stage == stage}))
    return stages, skipped


def reproduction(model: JaxModel, data: FitData, settings: SolverSettings) -> dict[str, float]:
    """How well the model with its own values reproduces the prediction the authors published.

    The model file carries the parameters of the published fit, so if the loader, the conditions of the
    groups and the model are right, our simulation of every point equals the published prediction
    (`FitData.published`) up to the tolerance of the solver. This is the check that a difference in the
    fit is a difference of the parameters and not of the model.

    Args:
        model: The model with the values of the published fit.
        data: Measurements of studies, with the published prediction.
        settings: The solver settings.

    Returns:
        `n` points compared, the relative difference as `median`, `p99` and `max` (against the published
        value, with a floor of a thousandth of the largest), and the cost of the training curves for
        our prediction (`cost`) and the published one (`cost_published`).
    """
    ours = np.asarray(Predictor(model, data, settings)())
    published = data.published
    known = np.isfinite(published) & np.isfinite(ours)
    floor = 1e-3 * np.max(np.abs(published[known])) if known.any() else 1.0
    relative = np.abs(ours[known] - published[known]) / np.maximum(np.abs(published[known]), floor)
    both = np.where(np.isfinite(published), ours, np.nan)
    return {
        "n": int(known.sum()),
        "median": float(np.median(relative)) if known.any() else float("nan"),
        "p99": float(np.percentile(relative, 99)) if known.any() else float("nan"),
        "max": float(relative.max()) if known.any() else float("nan"),
        "cost": objective(data, both),
        "cost_published": objective(data, published),
    }


#: columns of the table of a published fit which are no parameters
_RESULT_COLUMNS = ("run", "success", "duration", "cost", "message")


def read_published_fit(path: Path) -> tuple[dict[str, float], float]:
    """The estimates of the best start of a published fit and its cost.

    Args:
        path: The `optimization_result.tsv` of the fit, one row per start with the cost, the estimates
            and the start values `x0.<id>`.

    Returns:
        The estimate of every parameter by id and the lowest cost.
    """
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    best = min(rows, key=lambda row: float(row["cost"]))
    estimates = {
        name: float(value)
        for name, value in best.items()
        if name not in _RESULT_COLUMNS and not name.startswith("x0.")
    }
    return estimates, float(best["cost"])
