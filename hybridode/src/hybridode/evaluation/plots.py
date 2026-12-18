"""Figures of a trained model on the test patients: fits of single patients, predicted against simulated."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from hybridode.data.dataset import Panel
from hybridode.shared.plotting import INK, MECHANISTIC, MUTED, NETWORK, save_figure, style_axis

#: with more sampling times than this, markers would cover the curves
MANY_TIMES = 50


def spread_subjects(panel: Panel, n: int) -> np.ndarray:
    """Rows of `n` patients spread over the first input (the dose), then the second."""
    order = np.lexsort(panel.x.T[::-1])
    return order[np.linspace(0, len(order) - 1, min(n, len(order))).round().astype(int)]


def plot_fits(
    path: Path,
    panel: Panel,
    rows: np.ndarray,
    network_times: np.ndarray,
    network_prediction: np.ndarray,
    title: str,
    markers: bool = False,
) -> None:
    """Time courses of single patients: measurements, mechanistic model and network.

    Args:
        path: File of the figure.
        panel: The patients, usually the test patients.
        rows: The patients which are shown, one column each.
        network_times: Times of the predictions of the network.
        network_prediction: Predictions `(len(rows), len(network_times), n_observables)`.
        title: Title of the figure.
        markers: Mark the predicted values; the line between them is a linear
            interpolation, for a network which only predicts on a time grid.
    """
    n_rows, n_columns = len(panel.y_names), len(rows)
    many = len(panel.times) > MANY_TIMES
    figure = Figure(figsize=(2.4 * n_columns + 0.6, 1.7 * n_rows + 1.0), layout="constrained")
    axes = figure.subplots(n_rows, n_columns, sharex=True, sharey="row", squeeze=False)
    for j, row in enumerate(rows):
        inputs = ", ".join(
            f"{name} {value:.3g}" for name, value in zip(panel.x_names, panel.x[row], strict=True)
        )
        axes[0, j].set_title(inputs.replace(", ", "\n"), fontsize=7, color=INK, loc="left")
        for k in range(n_rows):
            axis = axes[k, j]
            style_axis(axis)
            mask = panel.mask[row, :, k]
            (truth,) = axis.plot(
                panel.times, panel.y_clean[row, :, k], color=MECHANISTIC, linewidth=1.5, linestyle="--"
            )
            (network,) = axis.plot(
                network_times,
                network_prediction[j, :, k],
                color=NETWORK,
                linewidth=1.8,
                marker="D" if markers else None,
                markersize=4,
                markerfacecolor="white",
            )
            data = axis.scatter(
                panel.times[mask],
                panel.y[row, mask, k],
                s=1 if many else 12,
                color=MUTED if many else INK,
                edgecolors="white",
                linewidths=0 if many else 0.5,
                # many measurements lie behind the curves
                zorder=1 if many else 3,
            )
    for k, name in enumerate(panel.y_names):
        axes[k, 0].set_ylabel(name, fontsize=8, color=INK)
    for axis in axes[-1]:
        axis.set_xlabel("time", fontsize=8, color=INK)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    figure.legend(
        [data, truth, network],
        ["measurements", "mechanistic model", "network"],
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=8,
        labelcolor=INK,
    )
    save_figure(figure, path)


def plot_parity(path: Path, panel: Panel, prediction: np.ndarray, title: str) -> None:
    """Predictions of the network against the simulated values without noise, one panel per observable."""
    n = len(panel.y_names)
    n_columns = min(n, 5)
    n_rows = -(-n // n_columns)
    figure = Figure(figsize=(2.6 * n_columns + 0.4, 2.7 * n_rows + 0.4), layout="constrained")
    axes = figure.subplots(n_rows, n_columns, squeeze=False)
    for axis in axes.flat[n:]:
        axis.set_visible(False)
    for k, (axis, name) in enumerate(zip(axes.flat[:n], panel.y_names, strict=True)):
        style_axis(axis)
        truth, predicted = panel.y_clean[..., k].ravel(), prediction[..., k].ravel()
        low, high = min(truth.min(), predicted.min()), max(truth.max(), predicted.max())
        axis.plot([low, high], [low, high], color=MUTED, linewidth=1.0)
        axis.scatter(truth, predicted, s=6, color=NETWORK, alpha=0.5, linewidths=0)
        axis.set_title(name, fontsize=8, color=INK, loc="left")
        axis.set_xlabel("mechanistic model", fontsize=8, color=INK)
        axis.set_aspect("equal", adjustable="datalim")
    for axis in axes[:, 0]:
        axis.set_ylabel("network", fontsize=8, color=INK)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)


def plot_residuals(path: Path, panel: Panel, prediction: np.ndarray, title: str) -> None:
    """The residuals `prediction - measurement` over the time, one panel per observable."""
    n = len(panel.y_names)
    figure = Figure(figsize=(3.4 * n + 0.4, 2.8), layout="constrained")
    axes = figure.subplots(1, n, squeeze=False)[0]
    for k, (axis, name) in enumerate(zip(axes, panel.y_names, strict=True)):
        style_axis(axis)
        mask = panel.mask[..., k]
        time = np.broadcast_to(panel.times, mask.shape)[mask]
        axis.axhline(0.0, color=MUTED, linewidth=1.0)
        axis.scatter(
            time, (prediction[..., k] - panel.y[..., k])[mask], s=4, color=NETWORK, alpha=0.5, linewidths=0
        )
        axis.set_title(name, fontsize=8, color=INK, loc="left")
        axis.set_xlabel("time", fontsize=8, color=INK)
    axes[0].set_ylabel("prediction - measurement", fontsize=8, color=INK)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)
