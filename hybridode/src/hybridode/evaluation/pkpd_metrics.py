"""Measures of a time course which PK and PD work reads: AUC, Cmax, tmax, and a check of its structure.

They answer a question which an error over many time points does not: whether the curve is wrong in
a way that matters clinically. All are computed on the sampling times of the data, for the prediction
and for the simulated values without noise alike, so the errors come from the model and not from the
grid. A curve between two sampling times is not looked at, and `tmax` has the resolution of the grid.
"""

import numpy as np

from hybridode.data.dataset import Panel


def auc(times: np.ndarray, curves: np.ndarray) -> np.ndarray:
    """The area under curves `(..., n_times)` by the trapezoidal rule over the sampling window."""
    return np.sum(0.5 * (curves[..., 1:] + curves[..., :-1]) * np.diff(times), axis=-1)


def pkpd_metrics(prediction: np.ndarray, panel: Panel) -> dict[str, dict[str, float]]:
    """The errors in AUC, Cmax and tmax of the predicted curves against the simulated ones, per observable.

    Args:
        prediction: Predictions of the shape of `panel.y`.
        panel: The patients which were predicted.

    Returns:
        For every observable `auc_rel_error` and `cmax_rel_error`, the mean over the patients of
        `|prediction - truth| / truth` (patients whose true value is not positive are left out), and
        `tmax_error`, the mean absolute difference of the times of the maximum, in the units of the
        time; zero is a legitimate `tmax`, so no ratio is formed.
    """
    result = {}
    for k, name in enumerate(panel.y_names):
        predicted, truth = prediction[..., k], panel.y_clean[..., k]
        errors = {}
        for label, hat, true in (
            ("auc", auc(panel.times, predicted), auc(panel.times, truth)),
            ("cmax", predicted.max(axis=-1), truth.max(axis=-1)),
        ):
            positive = true > 0
            errors[f"{label}_rel_error"] = (
                float(np.mean(np.abs(hat[positive] - true[positive]) / true[positive]))
                if positive.any()
                else float("nan")
            )
        errors["tmax_error"] = float(
            np.mean(np.abs(panel.times[predicted.argmax(axis=-1)] - panel.times[truth.argmax(axis=-1)]))
        )
        result[name] = errors
    return result


def negative_share(prediction: np.ndarray, panel: Panel) -> dict[str, float]:
    """The share of predicted values below zero, per observable whose simulated values never are.

    Nothing in a surrogate forbids a negative concentration; a count of zero is a result worth
    reporting. `nan` for an observable which can be negative.
    """
    return {
        name: float(np.mean(prediction[..., k] < 0)) if panel.y_clean[..., k].min() >= 0 else float("nan")
        for k, name in enumerate(panel.y_names)
    }
