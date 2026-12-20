"""Errors of predictions: the formulas which the tuning and the evaluation share.

The same formula serves both parts. What differs is the part of the split it is computed on and what
the number is used for: on the training and validation patients it helps to choose a model, on the test
patients it reports the quality of the chosen one.
"""

import numpy as np

from hybridode.data.dataset import TEST, Panel

#: shares of predictions within these factors of the measurement and of the measurements within these
#: widths of the error model (standard deviations) are reported, unless the caller passes the thresholds
#: of `configs/evaluation/layer1.toml`
FACTORS = (1.25, 1.5, 2.0)
SDS = (1.0, 2.0)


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
    return 1.0 - error / error_base if error_base > 0 else float("nan")


def fold_errors(
    prediction: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
    floor: float,
    factors: tuple[float, ...] = FACTORS,
) -> dict[str, float]:
    """The multiplicative error of the predictions against the measurements of one observable.

    The fold error of a point is `prediction / reference`. Only measurements of at least `floor`
    count, because ratios explode near zero, and a prediction below `floor` is raised to it so that a
    zero or negative prediction is a large but finite error.

    Returns:
        `n` points; `gmfe`, the geometric mean fold error (below 1 the model underpredicts on
        the whole); `afe`, the average absolute fold error (1 is perfect, 2 means a factor of two on
        average); `log_rmse`, the root mean square error of the logarithms; `nae`, the normalized
        absolute error, the mean of `|prediction - reference| / reference` (a mean, not a sum); and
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
        "gmfe": float(np.exp(log_fold.mean())),
        "afe": float(np.exp(np.abs(log_fold).mean())),
        "log_rmse": float(np.sqrt(np.mean(log_fold**2))),
        "nae": float(np.mean(np.abs(prediction - reference) / reference)),
        **{f"within_{f:g}": float(np.mean(np.abs(log_fold) <= np.log(f))) for f in factors},
    }


def coverage(
    prediction: np.ndarray,
    reference: np.ndarray,
    sigma: np.ndarray,
    mask: np.ndarray,
    widths: tuple[float, ...] = SDS,
) -> dict[str, float]:
    """The shares of the measurements within `widths` standard deviations of the prediction (one and two).

    Under the error model which produced the data they are 0.68 and 0.95. Shares far from these say
    that the error model is too narrow or too wide; they say nothing about the shape of a profile,
    because the points of one patient are not independent.
    """
    z = np.abs(reference - prediction)[mask] / sigma[mask]
    return {f"coverage_{width:g}sd": float(np.mean(z <= width)) for width in widths}


def panel_metrics(
    prediction: np.ndarray,
    panel: Panel,
    floors: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
    scale: np.ndarray | None = None,
    factors: tuple[float, ...] = FACTORS,
    widths: tuple[float, ...] = SDS,
) -> dict:
    """Errors of the predictions of the patients of one part of the split, per observable.

    Args:
        prediction: Predictions of the shape of `panel.y`.
        panel: The patients which were predicted, all of one part of the split
            (`Panel.subset`), so that the result says on which part it was computed.
        floors: Smallest measurement of every observable `(n_observables,)` which enters the fold
            errors; without it they are not computed.
        sigma: Standard deviation of every measurement under an error model, of the shape of
            `prediction`; without it the coverage is not computed.
        scale: Standard deviation of every observable `(n_observables,)` which `nrmse_truth` and
            `r2_truth` relate to, normally that of the population (`data.dataset.population_scale`), so that
            the numbers of different parts of the split are comparable; by default the standard
            deviation of the simulated values of the patients of `panel`.
        factors: The factors of the shares within a fold error.
        widths: The widths of the coverage, in standard deviations.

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
        ValueError: The panel holds patients of more than one part of the split.
    """
    parts = np.unique(panel.split)
    if len(parts) != 1:
        raise ValueError(f"the patients of one part of the split are needed, not {parts.tolist()}")
    observables = {}
    for k, name in enumerate(panel.y_names):
        truth, mask = panel.y_clean[..., k], panel.mask[..., k]
        spread = None if scale is None else scale[k]
        observables[name] = {
            "rmse_data": rmse(prediction[..., k], panel.y[..., k], mask),
            "mae_data": mae(prediction[..., k], panel.y[..., k], mask),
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
                prediction[..., k], panel.y[..., k], mask, float(floors[k]), factors
            )
        if sigma is not None:
            observables[name] |= coverage(prediction[..., k], panel.y[..., k], sigma[..., k], mask, widths)
    return {
        "split": str(parts[0]),
        "n_subjects": len(panel.x),
        "optimistic": str(parts[0]) != TEST,
        "observables": observables,
    }
