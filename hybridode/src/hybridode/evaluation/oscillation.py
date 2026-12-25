"""Cycle diagnostics and conserved quantities on the common sampling grid.

Which measures apply is stated by the data file and never by this module: `[evaluation] curve_metrics`
asks for the cycle measures of a periodic system instead of the PK endpoints, `cycle_pair` names the two
observables whose cycles are paired for the phase lag, and `[evaluation.invariant]` gives the conserved
quantity as a sum of terms. A system which states none of them gets none of these numbers.
"""

from itertools import pairwise

import numpy as np
from scipy.signal import find_peaks

from hybridode.data.config import DataConfig, Invariant
from hybridode.data.dataset import SyntheticData


def extrema(times: np.ndarray, curves: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    """Count interior peaks and summarize period, timing, extrema and peak times.

    Both curves use 5% of the true range as minimum prominence and a two-sample
    separation. SciPy uses the middle of a plateau (rounded down) and omits endpoints.
    """
    result = np.full((len(curves), 5 + len(times)), np.nan)
    for i, curve in enumerate(curves):
        prominence = max(0.05 * ranges[i], 1e-12)
        peaks = find_peaks(curve, prominence=prominence, distance=2)[0]
        troughs = find_peaks(-curve, prominence=prominence, distance=2)[0]
        result[i, 0] = len(peaks)
        if len(peaks) > 1:
            result[i, 1] = np.diff(times[peaks]).mean()
        if len(peaks):
            result[i, 2:4] = times[peaks[0]], curve[peaks].mean()
            result[i, 5 : 5 + len(peaks)] = times[peaks]
        if len(troughs):
            result[i, 4] = curve[troughs].mean()
    return result


def _mean(values: np.ndarray) -> float:
    valid = values[np.isfinite(values)]
    return float(valid.mean()) if valid.size else float("nan")


def _peaks(prediction: np.ndarray, part: SyntheticData, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The peak table of the truth and of the prediction of one observable, on the sampling grid."""
    k = part.y_names.index(name)
    truth = part.y_clean[..., k]
    ranges = np.ptp(truth, axis=1)
    return extrema(part.times, truth, ranges), extrema(part.times, prediction[..., k], ranges)


def _lag(leading: np.ndarray, following: np.ndarray) -> np.ndarray:
    """Mean time to the first peak of the following curve in each complete cycle of the leading one."""
    result = []
    for a, b in zip(leading[:, 5:], following[:, 5:], strict=True):
        delays = []
        for start, end in pairwise(a):
            matches = b[(b >= start) & (b < end)]
            if matches.size:
                delays.append(matches[0] - start)
        result.append(_mean(np.asarray(delays)))
    return np.array(result)


def cycle_metrics(prediction: np.ndarray, part: SyntheticData) -> dict[str, dict[str, float]]:
    """Compare trajectories individually, then aggregate with equal trajectory weights."""
    result = {}
    for name in part.y_names:
        ref, hat = _peaks(prediction, part, name)
        delta = np.abs(hat - ref)
        result[name] = {
            "period_rel_error": _mean(delta[:, 1] / ref[:, 1]),
            "period_valid": int(np.isfinite(delta[:, 1]).sum()),
            "first_peak_error": _mean(delta[:, 2]),
            "peak_height_error": _mean(delta[:, 3]),
            "trough_error": _mean(delta[:, 4]),
            "missing_peaks": int(np.maximum(ref[:, 0] - hat[:, 0], 0).sum()),
            "extra_peaks": int(np.maximum(hat[:, 0] - ref[:, 0], 0).sum()),
            "insufficient_true": int((ref[:, 0] < 2).sum()),
            "insufficient_pred": int((hat[:, 0] < 2).sum()),
        }
    return result


def lag_error(prediction: np.ndarray, part: SyntheticData, pair: tuple[str, str]) -> float:
    """The error of the phase lag of the paired cycles, the leading observable of `pair` first."""
    leading, following = (_peaks(prediction, part, name) for name in pair)
    true_lag, predicted_lag = (_lag(leading[i], following[i]) for i in (0, 1))
    return _mean(np.abs(predicted_lag - true_lag))


def invariant_metrics(
    prediction: np.ndarray, part: SyntheticData, invariant: Invariant, inputs: dict[str, float]
) -> dict[str, float]:
    """Evaluate the invariant on strictly positive trajectories, with each trajectory's own coefficients.

    Args:
        prediction: The prediction on the sampling grid.
        part: The trajectories with their truth and their inputs.
        invariant: The terms of the conserved quantity, from the data file.
        inputs: The value of every global input of the model, for a coefficient which does not vary.

    Returns:
        `invalid_orbit`, the number of trajectories left out because a prediction is not finite or not
        positive, and the median, the 95th percentile and the maximum of the absolute deviation of the
        invariant from the predicted initial value (`drift`), from the true one (`orbit`) and of the
        numerical reference from its own initial value (`truth_drift`).
    """
    valid = (np.isfinite(prediction) & (prediction > 0)).all(axis=(1, 2))
    result: dict[str, float] = {"invalid_orbit": int((~valid).sum())}

    def value(curves: np.ndarray) -> np.ndarray:
        total = np.zeros(curves.shape[:2])
        for term in invariant.terms:
            if isinstance(term.coefficient, str):
                name = term.coefficient
                coefficient = (
                    part.x[:, part.x_names.index(name), None]
                    if name in part.x_names
                    else np.full((len(curves), 1), inputs[name])
                )
            else:
                coefficient = np.full((len(curves), 1), term.coefficient)
            curve = curves[..., part.y_names.index(term.observable)]
            with np.errstate(divide="ignore", invalid="ignore"):
                total = total + term.weight * coefficient * (
                    np.log(curve) if term.transform == "log" else curve
                )
        return total

    truth = value(part.y_clean)
    values = value(prediction)[valid]
    for key, delta in (
        ("drift", values - values[:, :1]),
        ("orbit", values - truth[valid, :1]),
        ("truth_drift", truth - truth[:, :1]),
    ):
        absolute = np.abs(delta)
        typical = np.median(absolute, axis=1)
        for label, q in (("median", 0.5), ("p95", 0.95)):
            result[f"{key}_{label}"] = float(np.quantile(typical, q)) if typical.size else float("nan")
        result[f"{key}_max"] = float(absolute.max()) if absolute.size else float("nan")
    return result


def system_metrics(
    prediction: np.ndarray,
    part: SyntheticData,
    data: DataConfig,
    inputs: dict[str, float] | None,
) -> dict[str, float]:
    """The measures of the system as a whole, which belong to no single observable.

    The phase lag of the paired cycles where the data file names a `cycle_pair`, and the invariant where
    it states one and the values of the global inputs are known. A measure whose observables are not all
    measured (a projection which leaves one out) is left out.

    Args:
        prediction: The prediction on the sampling grid.
        part: The trajectories, one part of the split.
        data: The data configuration, which states which measures apply.
        inputs: The value of every global input of the model, or `None` where the model file is missing.

    Returns:
        The measures, empty where the system states none.
    """
    result: dict[str, float] = {}
    measured = set(part.y_names)
    if data.cycle_pair is not None and set(data.cycle_pair) <= measured:
        result["lag_error"] = lag_error(prediction, part, data.cycle_pair)
    invariant = data.invariant
    if invariant is not None and inputs is not None:
        names = {term.observable for term in invariant.terms}
        coefficients = {term.coefficient for term in invariant.terms if isinstance(term.coefficient, str)}
        known = all(name in part.x_names or name in inputs for name in coefficients)
        if names <= measured and known:
            result |= invariant_metrics(prediction, part, invariant, inputs)
    return result
