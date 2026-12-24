"""Figures of a trained model on the test patients: fits of single patients, predicted against simulated."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from hybridode.data.dataset import SyntheticData
from hybridode.setup.blocks.plotting import (
    INK,
    MECHANISTIC,
    MUTED,
    NETWORK,
    page_path,
    pages,
    save_figure,
    style_axis,
)

#: with more sampling times than this, markers would cover the curves
MANY_TIMES = 50


def spread_subjects(synthetic: SyntheticData, n: int) -> np.ndarray:
    """Rows of `n` patients spread over the first input (the dose), then the second."""
    order = np.lexsort(synthetic.x.T[::-1])
    return order[np.linspace(0, len(order) - 1, min(n, len(order))).round().astype(int)]


def plot_fits(
    path: Path,
    synthetic: SyntheticData,
    rows: np.ndarray,
    network_times: np.ndarray,
    network_prediction: np.ndarray,
    title: str,
    band: tuple[np.ndarray, np.ndarray] | None = None,
    column_titles: tuple[str, ...] = (),
) -> None:
    """Time courses of single patients: measurements, mechanistic model and network.

    Args:
        path: File of the figure.
        synthetic: The patients, usually the test patients.
        rows: The patients which are shown, one column each.
        network_times: Times of the predictions of the network.
        network_prediction: Predictions `(len(rows), len(network_times), n_observables)`.
        title: Title of the figure.
        band: Lower and upper edge of an interval around the prediction, of its shape.
        column_titles: A word above each patient, such as `best`.
    """
    n_columns = len(rows)
    many = len(synthetic.times) > MANY_TIMES
    for page, shown in enumerate(pages(len(synthetic.y_names))):
        n_rows = len(shown)
        figure = Figure(figsize=(2.4 * n_columns + 0.6, 1.7 * n_rows + 1.0), layout="constrained")
        axes = figure.subplots(n_rows, n_columns, sharex=True, sharey="row", squeeze=False)
        for j, row in enumerate(rows):
            inputs = ", ".join(
                f"{name} {value:.3g}" for name, value in zip(synthetic.x_names, synthetic.x[row], strict=True)
            )
            head = f"{column_titles[j]}\n" if column_titles else ""
            axes[0, j].set_title(head + inputs.replace(", ", "\n"), fontsize=7, color=INK, loc="left")
            for i, k in enumerate(shown):
                axis = axes[i, j]
                style_axis(axis)
                mask = synthetic.mask[row, :, k]
                (truth,) = axis.plot(
                    synthetic.times,
                    synthetic.y_clean[row, :, k],
                    color=MECHANISTIC,
                    linewidth=1.5,
                    linestyle="--",
                )
                if band is not None:
                    axis.fill_between(
                        network_times, band[0][j, :, k], band[1][j, :, k], color=NETWORK, alpha=0.15, lw=0
                    )
                (network,) = axis.plot(
                    network_times,
                    network_prediction[j, :, k],
                    color=NETWORK,
                    linewidth=1.8,
                )
                data = axis.scatter(
                    synthetic.times[mask],
                    synthetic.y[row, mask, k],
                    s=1 if many else 12,
                    color=MUTED if many else INK,
                    edgecolors="white",
                    linewidths=0 if many else 0.5,
                    # many measurements lie behind the curves
                    zorder=1 if many else 3,
                )
        for i, k in enumerate(shown):
            axes[i, 0].set_ylabel(synthetic.y_names[k], fontsize=8, color=INK)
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
        save_figure(figure, page_path(path, page))


def plot_parity(path: Path, synthetic: SyntheticData, prediction: np.ndarray, title: str) -> None:
    """Predictions against the simulated values without noise on all sampling times, one panel per observable.

    This is the check of the curve: it includes the times where nothing was measured.
    """
    for page, shown in enumerate(pages(len(synthetic.y_names))):
        n = len(shown)
        n_columns = min(n, 5)
        n_rows = -(-n // n_columns)
        figure = Figure(figsize=(2.6 * n_columns + 0.4, 2.7 * n_rows + 0.4), layout="constrained")
        axes = figure.subplots(n_rows, n_columns, squeeze=False)
        for axis in axes.flat[n:]:
            axis.set_visible(False)
        for axis, k in zip(axes.flat[:n], shown, strict=True):
            style_axis(axis)
            truth, predicted = synthetic.y_clean[..., k].ravel(), prediction[..., k].ravel()
            low, high = min(truth.min(), predicted.min()), max(truth.max(), predicted.max())
            axis.plot([low, high], [low, high], color=MUTED, linewidth=1.0)
            axis.scatter(truth, predicted, s=6, color=NETWORK, alpha=0.5, linewidths=0)
            axis.set_title(synthetic.y_names[k], fontsize=8, color=INK, loc="left")
            axis.set_xlabel("mechanistic model", fontsize=8, color=INK)
            axis.set_aspect("equal", adjustable="datalim")
        for axis in axes[:, 0]:
            axis.set_ylabel("network", fontsize=8, color=INK)
        figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
        save_figure(figure, page_path(path, page))
