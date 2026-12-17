"""Errors of predictions: the formulas which the tuning and the evaluation share.

The same formula serves both parts. What differs is the part of the split it is computed on and what
the number is used for: on the training and validation patients it helps to choose a model, on the test
patients it reports the quality of the chosen one.
"""

import numpy as np

from hybridode.data.dataset import Panel


def rmse(prediction: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Root mean square error, over the values where `mask` is true if there is one."""
    error = prediction - reference
    if mask is not None:
        error = error[mask]
    return float(np.sqrt(np.mean(error**2)))


def nrmse(prediction: np.ndarray, reference: np.ndarray) -> float:
    """Root mean square error relative to the standard deviation of the reference."""
    variance = float(np.var(reference))
    return rmse(prediction, reference) / np.sqrt(variance) if variance > 0 else float("nan")


def r2(prediction: np.ndarray, reference: np.ndarray) -> float:
    """Coefficient of determination against the reference."""
    variance = float(np.var(reference))
    if variance <= 0:
        return float("nan")
    return 1.0 - float(np.mean((prediction - reference) ** 2)) / variance


def panel_metrics(prediction: np.ndarray, panel: Panel) -> dict:
    """Errors of the predictions of the patients of one part of the split, per observable.

    Args:
        prediction: Predictions of the shape of `panel.y`.
        panel: The patients which were predicted, all of one part of the split
            (`Panel.subset`), so that the result says on which part it was computed.

    Returns:
        `split` and `n_subjects` of the patients, and for every observable in `observables`:
        `rmse_data` against the measurements which exist, `rmse_truth` against the simulated
        values without noise, `nrmse_truth` (`rmse_truth` relative to the standard deviation of the
        simulated values) and `r2_truth`.

    Raises:
        ValueError: The panel holds patients of more than one part of the split.
    """
    parts = np.unique(panel.split)
    if len(parts) != 1:
        raise ValueError(f"the patients of one part of the split are needed, not {parts.tolist()}")
    observables = {}
    for k, name in enumerate(panel.y_names):
        truth = panel.y_clean[..., k]
        observables[name] = {
            "rmse_data": rmse(prediction[..., k], panel.y[..., k], panel.mask[..., k]),
            "rmse_truth": rmse(prediction[..., k], truth),
            "nrmse_truth": nrmse(prediction[..., k], truth),
            "r2_truth": r2(prediction[..., k], truth),
        }
    return {"split": str(parts[0]), "n_subjects": len(panel.x), "observables": observables}
