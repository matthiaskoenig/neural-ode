"""Errors of predictions: the formulas which the tuning and the evaluation share.

The same formula serves both parts. What differs is the part of the split it is computed on and what
the number is used for: on the training and validation patients it helps to choose a model, on the test
patients it reports the quality of the chosen one. The formulas know no protocol: the thresholds (the
factors of the fold errors, the widths of the coverage) are arguments, which the evaluation takes from
`configs/evaluation.toml`.
"""

import math

import numpy as np

from hybridode.data.dataset import TEST, SyntheticData

#: the constant of the Gaussian log-density, `0.5 ln(2 pi)`: the training loss leaves it out
#: (it changes no gradient), the evaluation keeps it, because a held-out
#: likelihood and the information criteria are those of the density. The two differ by exactly this.
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


def nan_mean(values: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    """The mean over the values which are not `nan`, `nan` where there are none, without a warning.

    `np.nanmean` warns `Mean of empty slice` for a slice with no value, which is a result here, not a fault
    (a patient who has no measurement of an observable).
    """
    present = ~np.isnan(values)
    total = np.where(present, values, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / present.sum(axis=axis)


def rmse(prediction: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Root mean square error, over the values where `mask` is true if there is one."""
    error = prediction - reference
    if mask is not None:
        error = error[mask]
    return float(np.sqrt(np.mean(error**2)))


def nrmse(prediction: np.ndarray, reference: np.ndarray, scale: float | None = None) -> float:
    """Root mean square error relative to a standard deviation.

    Args:
        prediction: Predicted values.
        reference: The values to compare with.
        scale: The standard deviation to divide by, e.g. that of the population; by default the
            standard deviation of `reference`, which depends on which patients it holds.
    """
    scale = float(np.std(reference)) if scale is None else float(scale)
    return rmse(prediction, reference) / scale if scale > 0 else float("nan")


def r2(prediction: np.ndarray, reference: np.ndarray, scale: float | None = None) -> float:
    """Coefficient of determination against the reference, with the variance `scale ** 2`.

    By default the variance of `reference`; with the standard deviation of the population as `scale`
    it is one minus the squared normalized error, comparable between parts of the split.
    """
    scale = float(np.std(reference)) if scale is None else float(scale)
    if scale <= 0:
        return float("nan")
    return 1.0 - float(np.mean((prediction - reference) ** 2)) / scale**2


def mae(prediction: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean absolute error, over the values where `mask` is true if there is one."""
    error = prediction - reference
    if mask is not None:
        error = error[mask]
    return float(np.mean(np.abs(error)))


def skill_score(error: float, error_base: float) -> float:
    """The gain over the model to beat, `1 - error / error_base`: positive if closer than the baseline.

    `nan` where the error of the baseline is zero, which it is against the truth for the model
    which generated the data; then the errors against the data are compared.
    """
    return 1.0 - error / error_base if error_base > 1e-12 else float("nan")


def fold_errors(
    prediction: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    floor: float,
    factors: tuple[float, ...],
) -> dict[str, float]:
    """The multiplicative error of the predictions against the measurements of one observable.

    The fold error of a point is `prediction / reference`. Only measurements of at least `floor`
    count, because ratios explode near zero, and a prediction below `floor` is raised to it so that a
    zero or negative prediction is a large but finite error.

    Returns:
        `n` points; `afe`, the average fold error `exp(mean(ln(f)))` (the bias: below 1 the model
        underpredicts on the whole, 1 is unbiased); `gmfe`, the geometric mean fold error
        `exp(mean(|ln(f)|))` (the spread, at least 1: 2 means a factor of two on average); `log_rmse`,
        the root mean square error of the logarithms; `nae`, the normalized absolute error,
        the mean of `|prediction - reference| / reference` (a mean, not a sum); and
        `within_<factor>` (by default `within_1.25`, `within_1.5` and `within_2`), the shares of points
        within each of the `factors` in either direction. All are `nan` where no measurement reaches
        the floor.
    """
    keep = mask & (reference >= floor) & (reference > 0)
    if not keep.any():
        return {
            key: float("nan")
            for key in ("gmfe", "afe", "log_rmse", "nae", *(f"within_{f:g}" for f in factors))
        } | {"n": 0}
    reference, prediction = reference[keep], np.maximum(prediction[keep], max(floor, np.finfo(float).tiny))
    log_fold = np.log(prediction / reference)
    return {
        "n": int(keep.sum()),
        "afe": float(np.exp(log_fold.mean())),
        "gmfe": float(np.exp(np.abs(log_fold).mean())),
        "log_rmse": float(np.sqrt(np.mean(log_fold**2))),
        "nae": float(np.mean(np.abs(prediction - reference) / reference)),
        **{f"within_{f:g}": float(np.mean(np.abs(log_fold) <= np.log(f))) for f in factors},
    }


def coverage(
    prediction: np.ndarray,
    reference: np.ndarray,
    sigma: np.ndarray,
    mask: np.ndarray,
    widths: tuple[float, ...],
) -> dict[str, float]:
    """The shares of the measurements within `widths` standard deviations of the prediction.

    Under the error model which produced the data they are 0.68 and 0.95. Shares far from these say
    that the error model is too narrow or too wide; they say nothing about the shape of a profile,
    because the points of one patient are not independent. Where the standard deviation is zero (the
    regime without noise) a point is within every width if the prediction is exact and outside if not.
    """
    error, sd = np.abs(reference - prediction)[mask], sigma[mask]
    z = np.where(sd > 0, error / np.where(sd > 0, sd, 1.0), np.where(error == 0, 0.0, np.inf))
    return {f"coverage_{width:g}sd": float(np.mean(z <= width)) for width in widths}


def prediction_metrics(
    prediction: np.ndarray,
    synthetic: SyntheticData,
    floors: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
    scale: np.ndarray | None = None,
    factors: tuple[float, ...] | None = None,
    widths: tuple[float, ...] | None = None,
) -> dict:
    """Errors of the predictions of the patients of one part of the split, per observable.

    Args:
        prediction: Predictions of the shape of `synthetic.y`.
        synthetic: The patients which were predicted, all of one part of the split
            (`SyntheticData.subset`), so that the result says on which part it was computed.
        floors: Smallest measurement of every observable `(n_observables,)` which enters the fold
            errors; without it they are not computed.
        sigma: Standard deviation of every measurement under an error model, of the shape of
            `prediction`; without it the coverage is not computed.
        scale: Standard deviation of every observable `(n_observables,)` which `nrmse_truth` and
            `r2_truth` relate to, normally that of the population (`data.dataset.population_scale`), so that
            the numbers of different parts of the split are comparable; by default the standard
            deviation of the simulated values of the patients of `synthetic`.
        factors: The factors of the shares within a fold error, needed with `floors`.
        widths: The widths of the coverage, in standard deviations, needed with `sigma`.

    Returns:
        `split` and `n_subjects` of the patients, `optimistic` (true for every part but the test patients:
        the weights were fitted to the training patients and the setting was chosen on the validation
        patients, so the numbers are better than on new patients), and for every observable in `observables`:
        `rmse_data` and `mae_data` against the measurements, `rmse_truth`, `mae_truth`, `truth_std` (the
        standard deviation which is divided by), `nrmse_truth` (`rmse_truth` relative to it) and `r2_truth`
        against the simulated values without noise at the measured points, and `rmse_curve`, `mae_curve`,
        `nrmse_curve` and `r2_curve` against the same values on all sampling times, the check of the
        curve between the measurements; with `floors` also
        `fold` (see `fold_errors`), with `sigma` also the shares within one and two standard deviations.

    Raises:
        ValueError: The synthetic data hold patients of more than one part of the split, or `floors` come
            without `factors` or `sigma` without `widths`.
    """
    if (floors is not None and factors is None) or (sigma is not None and widths is None):
        raise ValueError("the fold errors need `factors` and the coverage needs `widths`")
    parts = np.unique(synthetic.split)
    if len(parts) != 1:
        raise ValueError(f"the patients of one part of the split are needed, not {parts.tolist()}")
    observables = {}
    for k, name in enumerate(synthetic.y_names):
        truth, mask = synthetic.y_clean[..., k], synthetic.mask[..., k]
        spread = None if scale is None else scale[k]
        observables[name] = {
            "rmse_data": rmse(prediction[..., k], synthetic.y[..., k], mask),
            "nrmse_data": nrmse(prediction[..., k][mask], synthetic.y[..., k][mask], spread),
            "r2_data": r2(prediction[..., k][mask], synthetic.y[..., k][mask], spread),
            "mae_data": mae(prediction[..., k], synthetic.y[..., k], mask),
            "rmse_truth": rmse(prediction[..., k], truth, mask),
            "mae_truth": mae(prediction[..., k], truth, mask),
            "truth_std": float(np.std(truth[mask])) if scale is None else float(scale[k]),
            "nrmse_truth": nrmse(prediction[..., k][mask], truth[mask], spread),
            "r2_truth": r2(prediction[..., k][mask], truth[mask], spread),
            # the curve against the truth on all sampling times, also where nothing was measured
            "rmse_curve": rmse(prediction[..., k], truth),
            "mae_curve": mae(prediction[..., k], truth),
            "nrmse_curve": nrmse(
                prediction[..., k], truth, spread if scale is not None else float(np.std(truth))
            ),
            "r2_curve": r2(prediction[..., k], truth, spread if scale is not None else float(np.std(truth))),
        }
        if floors is not None:
            observables[name]["fold"] = fold_errors(
                prediction[..., k], synthetic.y[..., k], mask, float(floors[k]), factors
            )
        if sigma is not None:
            observables[name] |= coverage(
                prediction[..., k], synthetic.y[..., k], sigma[..., k], mask, widths
            )
    return {
        "split": str(parts[0]),
        "n_subjects": len(synthetic.x),
        "optimistic": str(parts[0]) != TEST,
        "observables": observables,
    }


def e_kappa(log_errors: np.ndarray) -> float:
    """The summed squared error of the logarithms, `e_kappa = sum (ln estimate - ln reference)^2`.

    The errors `ln estimate - ln reference` are those of all fitted parameters.
    """
    return float(np.sum(np.asarray(log_errors) ** 2))


def recovery_rate(starts: np.ndarray, reference: np.ndarray, fold: float) -> tuple[int, int]:
    """How many starts of a multistart recover the reference values, and how many there are.

    A start recovers them if each of its parameters lies within `fold` of the reference value.

    Args:
        starts: The fitted parameters of the starts `(n_starts, n_parameters)`.
        reference: The values to find `(n_parameters,)`.
        fold: The factor (above 1) which a parameter may differ from the reference by.

    Returns:
        The number of starts which recover the parameters, and the number of starts; `Q = R_ok / R`.
    """
    recovered = np.all(np.abs(np.log(starts / reference)) <= np.log(fold), axis=1)
    return int(recovered.sum()), len(recovered)
