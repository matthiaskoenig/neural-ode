"""The final numbers: runs of one frozen configuration with fresh seeds, on the test patients.

During the tuning one seed decides a trial, and the spread over seeds only says whether a difference is
real. What is reported comes from new runs of the frozen configuration with fresh seeds, evaluated once on
the test patients, as the mean and the spread over the seeds. Giving every model the same seeds makes the
runs comparable in pairs. The spread holds the seed of the initial weights and of the batches only; the
data and its split are the same in every run.
"""

import json
from pathlib import Path

import numpy as np

from hybridode.data.dataset import TEST
from hybridode.evaluation.uncertainty import MEASUREMENT_PARAMETER
from hybridode.setup.variants import REGISTRY


def _flatten(prefix: str, value: object, out: dict[str, float]) -> None:
    """The numbers of a nested metrics dict by their path."""
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else key, item, out)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        out[prefix] = float(value)


def _spread(values: np.ndarray) -> dict[str, float]:
    """Mean, standard deviation of the sample, minimum, maximum and the value of every run, in run order.

    `nan` where no run has a value, and for the standard deviation of one value.
    """
    each = [float(value) for value in values]
    if np.isnan(values).all():
        return dict.fromkeys(("mean", "std", "min", "max"), float("nan")) | {"values": each}
    return {
        "mean": float(np.nanmean(values)),
        "std": float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else float("nan"),
        "min": float(np.nanmin(values)),
        "max": float(np.nanmax(values)),
        "values": each,
    }


def _spread_by_path(items: list[dict]) -> dict[str, dict[str, float]]:
    """The spread over the runs of every number in nested dicts, by its path; `nan` where a run has none."""
    flat = []
    for item in items:
        numbers: dict[str, float] = {}
        _flatten("", item, numbers)
        flat.append(numbers)
    return {
        path: _spread(np.array([numbers.get(path, float("nan")) for numbers in flat])) for path in flat[0]
    }


def with_ensemble(summary: dict, scores: dict) -> dict:
    """The summary with the scores of the deep ensemble of the runs (`ensemble.evaluate_ensemble`) added.

    The ensemble is one model, so a score has one value and no spread over the runs (`std` is `nan`); it
    stands next to the `measurement` scores of the runs under `uncertainty.measurement + parameter`.
    """
    ensemble = _spread_by_path([{"uncertainty": {MEASUREMENT_PARAMETER: scores[MEASUREMENT_PARAMETER]}}])
    return summary | {"evaluation": summary["evaluation"] | ensemble}


def summarize(directories: list[Path]) -> dict:
    """The measures on the test patients of several runs as mean and spread over their seeds.

    Args:
        directories: Runs of one configuration which `evaluate` has evaluated, one per seed. The fit of
            variant A has no seed to vary: one run is a summary without spread (`std` is `nan`).

    Returns:
        `seeds`, `runs`, `n_subjects` of the test patients, `observables`: for every observable and
        every measure the `mean`, `std` (of the sample), `min` and `max` over the runs and the `values` of
        the runs in the order of `seeds`, `system`: the same for the measures of the system as a whole
        (empty where the data file states none), and `evaluation`:
        the same for every number which `evaluate` added next to them (the measures on the training and
        validation patients, the information criteria, the solver and the cost), by its path such as
        `train.observables.C.rmse_data` or `runtime.gradient_seconds_per_batch`.

    Raises:
        ValueError: No run, fewer than two runs of a trained variant, runs which differ in data, network
            or variant, a seed which occurs twice, or a run which `evaluate` has not evaluated.
    """
    if not directories:
        raise ValueError("there is no run to summarize")
    records = [json.loads((directory / "run.json").read_text()) for directory in directories]
    if len(directories) < 2 and REGISTRY[records[0]["variant"]].trained:
        raise ValueError("a spread over seeds needs at least two runs")
    for key in ("data", "network", "variant", "dataset"):
        if len({record.get(key) for record in records}) != 1:
            raise ValueError(f"the runs differ in {key}")
    seeds = [record["training_seed"] for record in records]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"a seed occurs twice: {seeds}")
    metrics, evaluations = [], []
    for directory in directories:
        record = json.loads((directory / "metrics.json").read_text())
        if TEST not in record:
            raise ValueError(f"{directory.name} has not been evaluated on the test patients")
        metrics.append(record[TEST])
        evaluations.append(record.get("evaluation", {}))
    result: dict = {
        "noise_free": bool(evaluations[0].get("noise_free")),
        "seeds": seeds,
        "runs": len(directories),
        "n_subjects": metrics[0]["n_subjects"],
        "observables": {},
        "system": _spread_by_path([run.get("system", {}) or {} for run in metrics]),
        "evaluation": _spread_by_path(evaluations),
    }
    for name in metrics[0]["observables"]:
        flat = []
        for run in metrics:
            numbers: dict[str, float] = {}
            _flatten("", run["observables"][name], numbers)
            flat.append(numbers)
        result["observables"][name] = {
            measure: _spread(np.array([numbers[measure] for numbers in flat])) for measure in flat[0]
        }
    return result
