"""The goodness of fit of a model against measurements: the objective and the classical PK/PD measures.

This is the format of the report of a fit of the published PBPK models (the apixaban model 0.7.0), so a
mechanistic model, a surrogate and a hybrid model are judged by the same tables, whatever the data
are. All formulas were checked against the tables of that fit, to the last digit.

**Residual and weight.** The residual of a point is normalized by the mean of the data of its curve,
`r = (y - f) / mean(y of the curve)`, which makes curves of different quantities comparable. The weight
of a point is `w = (n_k / N_k) * |y| / sd`: the weight `n_k` of its curve (the number of subjects)
divided by the number `N_k` of points of the curve, times the inverse coefficient of variation of the
point. A missing standard deviation of a curve with standard deviations is replaced by its largest one,
a curve without any has the factor 2. The weighted residual is `IWRES = sqrt(w) * r`, and the objective
of the fit is `cost = 1/2 * sum(IWRES ** 2)` over the training curves.

**Measures.** With the residual `e = y - f`: `MSE`, `RMSE`, `NRMSE` (the residuals normalized by the mean
of the curve), `RMSE_w` (the root mean square of `IWRES`), `R2`, and `AIC = n ln(MSE) + 2 k`,
`BIC = n ln(MSE) + k ln(n)` with `k` the number of fitted parameters, which are those of a least squares
fit up to a constant and only compare models on the same data (`AIC_fit` and `BIC_fit` of the protocol).
`AIC_sd` and `BIC_sd` are the common formula of every model: the sum of the squared residuals over the known
standard deviation of the measurement, plus `2 k` or `k ln(n)`, over the points which have a standard
deviation. The fold error is `f / y` over the points
where both are positive; `within_x` is the share of points between `1 / x` and `x`, and the two measures
named after it are the **geometric mean of the fold errors, `AFE = exp(mean(ln(f / y)))`, below one if
the model under-predicts, and the mean of their size, `GMFE = exp(mean(|ln(f / y)|))`, which is at least
one**. (`shared.metrics.fold_errors` names the two the other way round; the names here are those of the
report which is reproduced.) `within_1sd` and `within_2sd` are the shares of points with `|e| / sd`
of at most one and two, over the points which have a standard deviation.

Where the values without noise are known (simulated data) there are two more columns, `RMSE_truth` and
`R2_truth`, the error against the truth, which has no noise floor.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hybridode.data.fitdata import FitData

#: the kinds whose curves enter the objective
COST_KINDS = ("training",)
#: weight factor of a curve which has no standard deviation: the weight of a coefficient of variation of 0.5
NO_SD_FACTOR = 2.0
#: the factors of the shares of points within a fold
FOLDS = (1.25, 1.5, 2.0)

KIND_COLUMNS = (
    "n", "k", "cost", "MSE", "RMSE", "NRMSE", "RMSE_w", "R2", "within_2fold", "AIC", "BIC", "GMFE", "AFE",
    "within_1.25fold", "within_1.5fold", "within_1sd", "within_2sd", "AIC_sd", "BIC_sd",
)  # fmt: skip
OBSERVABLE_COLUMNS = (
    "n", "RMSE", "NRMSE", "median_sd", "GMFE", "AFE", "within_1.25fold", "within_1.5fold", "within_2fold",
    "within_1sd", "within_2sd",
)  # fmt: skip
MAPPING_COLUMNS = (
    "n", "MSE", "RMSE", "NRMSE", "RMSE_w", "R2", "within_2fold", "GMFE", "AFE", "within_1.25fold",
    "within_1.5fold", "within_1sd", "within_2sd",
)  # fmt: skip
TRUTH_COLUMNS = ("RMSE_truth", "R2_truth")


@dataclass(frozen=True)
class Residuals:
    """The residuals of a prediction and what they are made of.

    Attributes:
        curve_mean: Mean of the data of the curve of every point.
        weight: Weight of every point in the objective.
        weighted: The weighted residual `IWRES` of every point.
    """

    curve_mean: np.ndarray
    weight: np.ndarray
    weighted: np.ndarray


def residuals(data: FitData, prediction: np.ndarray) -> Residuals:
    """The normalized, weighted residuals of the points, as the objective of the fit defines them."""
    n_curves = len(data.curve_names)
    order = np.argsort(data.curve, kind="stable")
    starts = np.searchsorted(data.curve[order], np.arange(n_curves))
    count = np.bincount(data.curve, minlength=n_curves).astype(float)
    mean = np.bincount(data.curve, weights=data.value, minlength=n_curves) / np.maximum(count, 1)
    known = np.isfinite(data.sd) & (data.sd > 0)
    sd_sorted = np.where(known, data.sd, np.nan)[order]
    nonempty = count > 0
    largest = np.full(n_curves, np.nan)
    if len(order):
        largest[nonempty] = np.fmax.reduceat(sd_sorted, starts[nonempty])
    sd = np.where(known, data.sd, largest[data.curve])
    variation = np.where(np.isfinite(sd), np.abs(data.value) / sd, NO_SD_FACTOR)
    weight = (data.curve_weight[data.curve] / count[data.curve]) * variation
    curve_mean = mean[data.curve]
    with np.errstate(divide="ignore", invalid="ignore"):
        weighted = np.sqrt(weight) * (data.value - prediction) / curve_mean
    return Residuals(curve_mean=curve_mean, weight=weight, weighted=weighted)


def objective(data: FitData, prediction: np.ndarray, kinds: tuple[str, ...] = COST_KINDS) -> float:
    """The cost of the fit: half the sum of the squared weighted residuals of the curves of these kinds."""
    selected = data.kind_points(*kinds)
    return 0.5 * float(np.nansum(residuals(data, prediction).weighted[selected] ** 2))


def _fold(value: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """The fold errors `prediction / value` of the points where both are positive."""
    both = (value > 0) & (prediction > 0)
    return prediction[both] / value[both]


def _measures(
    data: FitData, prediction: np.ndarray, rows: np.ndarray, residual: Residuals, columns: tuple[str, ...]
) -> dict[str, float]:
    """The measures of the points `rows`, for the columns which are asked for."""
    y, f = data.value[rows], prediction[rows]
    e = y - f
    out: dict[str, float] = {"n": len(rows)}
    nan = float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        out["MSE"] = float(np.mean(e**2)) if len(rows) else nan
        out["RMSE"] = float(np.sqrt(out["MSE"]))
        out["NRMSE"] = float(np.sqrt(np.nanmean((e / residual.curve_mean[rows]) ** 2))) if len(rows) else nan
        out["RMSE_w"] = float(np.sqrt(np.nanmean(residual.weighted[rows] ** 2))) if len(rows) else nan
        total = float(np.sum((y - y.mean()) ** 2)) if len(rows) else nan
        out["R2"] = 1.0 - float(np.sum(e**2)) / total if total > 0 else nan
        fold = _fold(y, f)
        log = np.log(fold)
        for factor in FOLDS:
            share = np.mean((fold >= 1 / factor) & (fold <= factor)) if len(fold) else nan
            out[f"within_{factor:g}fold"] = 100.0 * float(share)
        out["GMFE"] = float(np.exp(np.mean(np.abs(log)))) if len(fold) else nan
        out["AFE"] = float(np.exp(np.mean(log))) if len(fold) else nan
        sd = data.sd[rows]
        known = np.isfinite(sd) & (sd > 0)
        z = np.abs(e[known]) / sd[known]
        out["within_1sd"] = 100.0 * float(np.mean(z <= 1)) if known.any() else nan
        out["within_2sd"] = 100.0 * float(np.mean(z <= 2)) if known.any() else nan
        out["median_sd"] = float(np.median(sd[known])) if known.any() else nan
        if "RMSE_truth" in columns:
            truth = data.truth[rows]
            out["RMSE_truth"] = float(np.sqrt(np.mean((f - truth) ** 2))) if len(rows) else nan
            spread = float(np.sum((truth - truth.mean()) ** 2)) if len(rows) else nan
            out["R2_truth"] = 1.0 - float(np.sum((f - truth) ** 2)) / spread if spread > 0 else nan
    return out


def _grouped(*keys: np.ndarray) -> list[tuple[tuple[int, ...], np.ndarray]]:
    """The indices of the points of every combination of the keys which occurs, in order of the keys."""
    shape = tuple(int(key.max()) + 1 if len(key) else 1 for key in keys)
    combined = np.ravel_multi_index(tuple(key.astype(np.intp) for key in keys), shape)
    order = np.argsort(combined, kind="stable")
    present, starts = np.unique(combined[order], return_index=True)
    bounds = [*starts, len(order)]
    return [
        (tuple(int(i) for i in np.unravel_index(code, shape)), order[bounds[g] : bounds[g + 1]])
        for g, code in enumerate(present)
    ]


@dataclass(frozen=True)
class FitTables:
    """The three tables of the goodness of fit: per kind, per kind and observable, per mapping.

    Attributes:
        kinds: One row per kind of curve, with the cost (training only), the information criteria and
            the measures of its points.
        observables: One row per kind and observable.
        mappings: One row per mapping and kind: a series of a study, or the curves of one dose group
            and observable.
    """

    kinds: list[dict]
    observables: list[dict]
    mappings: list[dict]

    def write(self, directory: Path) -> None:
        """Writes `metrics.tsv`, `metrics_observables.tsv` and `metrics_mappings.tsv` like the fit report."""
        directory.mkdir(parents=True, exist_ok=True)
        for name, rows in (
            ("metrics", self.kinds),
            ("metrics_observables", self.observables),
            ("metrics_mappings", self.mappings),
        ):
            if not rows:
                continue
            with (directory / f"{name}.tsv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def fit_tables(data: FitData, prediction: np.ndarray, n_parameters: int = 0) -> FitTables:
    """The classical measures of a prediction against the data, as the report of a fit gives them.

    Args:
        data: The measurements.
        prediction: The prediction of every point, `(len(data),)`.
        n_parameters: Number of fitted parameters `k` of the information criteria; zero if nothing was fitted.

    Returns:
        The three tables. Columns which have no value for a row, such as the cost of a kind which does
        not enter the objective, are `nan`. With known truth every row has `RMSE_truth` and `R2_truth`.
    """
    residual = residuals(data, prediction)
    truth = TRUTH_COLUMNS if data.has_truth else ()
    kinds = []
    for (kind,), rows in _grouped(data.point_kind):
        m = _measures(data, prediction, rows, residual, truth)
        n, mse = m["n"], m["MSE"]
        m["k"] = n_parameters
        m["cost"] = (
            0.5 * float(np.nansum(residual.weighted[rows] ** 2))
            if data.kinds[kind] in COST_KINDS
            else float("nan")
        )
        with np.errstate(
            divide="ignore"
        ):  # a model which is exact has an information criterion of minus infinity
            m["AIC"] = n * np.log(mse) + 2 * n_parameters
            m["BIC"] = n * np.log(mse) + n_parameters * np.log(n)
        # the likelihood with the standard deviation of the measurement, which is known, up to the constant
        # which every model has alike; the points without a standard deviation do not count
        sd = data.sd[rows]
        known = np.isfinite(sd) & (sd > 0)
        chi2 = float(np.sum(((data.value[rows] - prediction[rows])[known] / sd[known]) ** 2))
        m["AIC_sd"] = chi2 + 2 * n_parameters
        m["BIC_sd"] = chi2 + n_parameters * np.log(max(int(known.sum()), 1))
        kinds.append({"kind": data.kinds[kind]} | {c: m[c] for c in (*KIND_COLUMNS, *truth)})
    observables = []
    for (kind, observable), rows in _grouped(data.point_kind, data.point_observable):
        m = _measures(data, prediction, rows, residual, truth)
        observables.append(
            {"kind": data.kinds[kind], "observable": data.observables[observable]}
            | {c: m[c] for c in (*OBSERVABLE_COLUMNS, *truth)}
        )
    mappings = []
    for (mapping, kind), rows in _grouped(data.point_mapping, data.point_kind):
        m = _measures(data, prediction, rows, residual, truth)
        mappings.append(
            {
                "experiment": data.labels[data.mapping_label[mapping]],
                "mapping": data.mappings[mapping],
                "kind": data.kinds[kind],
            }
            | {c: m[c] for c in (*MAPPING_COLUMNS, *truth)}
        )
    return FitTables(kinds=kinds, observables=observables, mappings=mappings)


def agreement(
    data: FitData, prediction: np.ndarray, kinds: tuple[str, ...] = COST_KINDS
) -> tuple[float, float]:
    """The bias and the standard deviation of `log10(prediction / value)` over the points of these kinds.

    They are the centre and the width of the band of the goodness of fit and of the limits of agreement
    of the Bland-Altman plot, `bias +- 1.96 * sd`. Only points with a positive value and prediction have
    a ratio. If no curve is of one of the kinds, as when nothing is fitted, all points are used.
    """
    rows = data.kind_points(*kinds)
    if not rows.any():
        rows = np.ones(len(data), dtype=bool)
    y, f = data.value[rows], prediction[rows]
    both = (y > 0) & (f > 0)
    d = np.log10(f[both] / y[both])
    return (float(d.mean()), float(d.std(ddof=1))) if len(d) > 1 else (float("nan"), float("nan"))
