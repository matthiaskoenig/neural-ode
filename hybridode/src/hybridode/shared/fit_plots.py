"""The figures of the goodness of fit, in the layout of the report of a fit of a published model.

Four figures, for any model and any data (`FitData`): the prediction against the measurement, the
agreement of the two as a ratio (Bland-Altman), the weighted residuals per mapping, and the time
course of single curves. One panel per kind of curve, one colour per study or dose group. With many
points a scatter figure shows a random subset, with a fixed seed and the number in the title.
"""

from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from hybridode.data.fitdata import FitData
from hybridode.shared.fit_metrics import FitTables, agreement, residuals
from hybridode.shared.plotting import GRID, INK, MECHANISTIC, MUTED, NETWORK, save_figure, style_axis

#: points of a scatter panel above which a random subset is drawn
MAX_SCATTER = 20_000
#: with more labels than this the legend would cover the figure
MAX_LEGEND = 40
TWOFOLD = "#8b1a1a"
LIMIT = 1.96  # limits of agreement, in standard deviations


def _colors(n: int) -> list:
    """One colour for each of `n` labels."""
    cmap = colormaps["tab20" if n > 10 else "tab10"]
    return [cmap(i % cmap.N) for i in range(n)]


def _row(tables: FitTables, kind: str) -> dict:
    return next((row for row in tables.kinds if row["kind"] == kind), {})


def _box(row: dict, names: tuple[tuple[str, str], ...]) -> str:
    """The text of the box of a panel: `(label, column)` pairs of the row of a kind."""
    return ", ".join(
        f"{label} = {row[column]:.3g}"
        for label, column in names
        if column in row and np.isfinite(row[column])
    )


def _panels(
    data: FitData, prediction: np.ndarray, tables: FitTables, ratio: bool, path: Path, title: str
) -> None:
    """Goodness of fit (`ratio` false) or Bland-Altman (`ratio` true): one panel per kind."""
    colors = _colors(len(data.labels))
    bias, spread = agreement(data, prediction)
    rng = np.random.default_rng(0)
    kinds = [k for k in range(len(data.kinds)) if (data.point_kind == k).any()]
    figure = Figure(figsize=(5.2 * len(kinds) + 2.6, 5.2), layout="constrained")
    axes = np.atleast_1d(figure.subplots(1, len(kinds), squeeze=False)[0])
    for axis, kind in zip(axes, kinds, strict=True):
        style_axis(axis)
        rows = np.flatnonzero((data.point_kind == kind) & (data.value > 0) & (prediction > 0))
        total = int((data.point_kind == kind).sum())
        shown = rows if len(rows) <= MAX_SCATTER else np.sort(rng.choice(rows, MAX_SCATTER, replace=False))
        y, f = data.value[shown], prediction[shown]
        x_values, y_values = (np.sqrt(f * y), np.log10(f / y)) if ratio else (y, f)
        axis.scatter(
            x_values,
            y_values,
            s=22,
            c=[colors[i] for i in data.point_label[shown]],
            edgecolors=INK,
            linewidths=0.4,
            alpha=0.8,
        )
        axis.set_xscale("log")
        if ratio:
            axis.axhline(0, color="black", linewidth=1.2)
            axis.axhspan(bias - LIMIT * spread, bias + LIMIT * spread, color=GRID, alpha=0.8, zorder=0)
            for level in (bias - LIMIT * spread, bias + LIMIT * spread):
                axis.axhline(level, color="black", linestyle="--", linewidth=0.9)
            axis.axhline(bias, color="black", linestyle="-.", linewidth=0.9)
            for level in (np.log10(0.5), np.log10(2.0)):
                axis.axhline(level, color=TWOFOLD, linestyle=":", linewidth=1.4)
            axis.set_xlabel("geometric mean of prediction and measurement", fontsize=9, color=INK)
            axis.set_ylabel("log10 (prediction / measurement)", fontsize=9, color=INK)
            # the box carries the agreement of the points of the panel, the band that of the training curves
            own = np.log10(prediction[rows] / data.value[rows])
            inside = np.mean(np.abs(own - bias) <= LIMIT * spread) if len(own) else np.nan
            text = (
                f"bias = {10 ** own.mean():.2f}x, SD = {10 ** own.std(ddof=1):.2f}x, "
                f"within the limits of the training data = {100 * inside:.0f}%"
                if len(own) > 1
                else ""
            )
        else:
            axis.set_yscale("log")
            both = np.concatenate([y_values, x_values]) if len(y_values) else np.array([1.0, 10.0])
            low, high = both.min() / 2, both.max() * 2
            grid = np.array([low, high])
            axis.set_xlim(low, high)
            axis.set_ylim(low, high)
            axis.fill_between(
                grid,
                grid * 10 ** (bias - LIMIT * spread),
                grid * 10 ** (bias + LIMIT * spread),
                color=GRID,
                alpha=0.8,
                zorder=0,
            )
            for factor, style in (
                (10 ** (bias - LIMIT * spread), "--"),
                (10 ** (bias + LIMIT * spread), "--"),
            ):
                axis.plot(grid, grid * factor, color="black", linestyle=style, linewidth=0.9)
            axis.plot(grid, grid * 10**bias, color="black", linestyle="-.", linewidth=0.9)
            axis.plot(grid, grid, color="black", linewidth=1.2)
            for factor in (0.5, 2.0):
                axis.plot(grid, grid * factor, color=TWOFOLD, linestyle=":", linewidth=1.4)
            axis.set_xlabel("measurement", fontsize=9, color=INK)
            axis.set_ylabel("prediction", fontsize=9, color=INK)
            text = _box(
                _row(tables, data.kinds[kind]),
                (
                    ("R2", "R2"),
                    ("NRMSE", "NRMSE"),
                    ("RMSE_w", "RMSE_w"),
                    ("GMFE", "GMFE"),
                    ("AFE", "AFE"),
                    ("2-fold %", "within_2fold"),
                    ("2 SD %", "within_2sd"),
                ),
            )
        axis.set_title(
            f"{data.kinds[kind]} (n = {len(shown)}" + (f" of {total})" if len(shown) < total else ")"),
            fontsize=10,
            color=INK,
        )
        axis.text(
            0.03,
            0.97,
            text,
            transform=axis.transAxes,
            va="top",
            fontsize=7,
            color=INK,
            wrap=True,
            bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": MUTED, "alpha": 0.9},
        )
    handles = [
        Line2D(
            [], [], marker="o", linestyle="", color=colors[i], markeredgecolor=INK, markersize=6, label=label
        )
        for i, label in enumerate(data.labels)
    ]
    if len(handles) <= MAX_LEGEND:
        figure.legend(handles=handles, loc="outside right upper", frameon=False, fontsize=7, labelcolor=INK)
    figure.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    save_figure(figure, path)


def plot_goodness_of_fit(
    path: Path, data: FitData, prediction: np.ndarray, tables: FitTables, title: str
) -> None:
    """The prediction against the measurement, per kind of curve, on logarithmic axes.

    The diagonal is a perfect prediction and the dotted lines are twofold. The grey band is the agreement
    of the training curves, bias and limits of agreement as lines parallel to the diagonal, the same band
    the Bland-Altman plot draws. The box of a panel carries its measures.
    """
    _panels(data, prediction, tables, False, path, title)


def plot_bland_altman(
    path: Path, data: FitData, prediction: np.ndarray, tables: FitTables, title: str
) -> None:
    """The ratio of prediction and measurement against the geometric mean of the two, per kind of curve.

    A bias away from one is a systematic over- or under-prediction, wide limits are a large scatter, and a
    trend over the mean is a model which describes the large or the small values better.
    """
    _panels(data, prediction, tables, True, path, title)


def plot_residual_boxplot(path: Path, data: FitData, prediction: np.ndarray, title: str) -> None:
    """The squared weighted residuals of every mapping as a box, on a logarithmic axis.

    The residuals are those the objective squares and sums, so a mapping with a high box is one which the
    fit pays for. The colour is the kind of the mapping.
    """
    weighted = residuals(data, prediction).weighted ** 2
    kind_colors = dict(zip(range(len(data.kinds)), _colors(len(data.kinds)), strict=False))
    items = []
    for mapping in range(len(data.mappings)):
        for kind in range(len(data.kinds)):
            rows = (data.point_mapping == mapping) & (data.point_kind == kind) & (weighted > 0)
            if rows.any():
                items.append((mapping, kind, weighted[rows]))
    figure = Figure(figsize=(max(7.0, 0.22 * len(items) + 2), 5.5), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    box = axis.boxplot(
        [values for _, _, values in items],
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK},
        widths=0.7,
    )
    for patch, (_, kind, _) in zip(box["boxes"], items, strict=True):
        patch.set(facecolor=kind_colors[kind], alpha=0.7, edgecolor=INK, linewidth=0.5)
    axis.set_yscale("log")
    names = [f"{data.labels[data.mapping_label[m]]} | {data.mappings[m]}" for m, _, _ in items]
    axis.set_xticks(range(1, len(items) + 1), names, rotation=90, fontsize=5 if len(items) > 60 else 7)
    axis.set_ylabel("weighted residual squared", fontsize=9, color=INK)
    axis.legend(
        [Line2D([], [], color=kind_colors[k], linewidth=6, alpha=0.7) for k in range(len(data.kinds))],
        data.kinds,
        frameon=False,
        fontsize=8,
    )
    figure.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    save_figure(figure, path)


def select_curves(data: FitData, n: int) -> np.ndarray:
    """`n` curves spread over the curves of the data, for a figure of time courses."""
    return np.linspace(0, len(data.curve_names) - 1, min(n, len(data.curve_names))).round().astype(int)


def _draw_curve(axis, data: FitData, prediction: np.ndarray, curve: int) -> list:
    """The measurements, the error bars, the prediction and what else is known of one curve."""
    rows = np.flatnonzero(data.curve == curve)
    rows = rows[np.argsort(data.time[rows])]
    time = data.time[rows]
    many = len(rows) > 60
    style_axis(axis)
    sd = data.sd[rows]
    bars = np.isfinite(sd)
    if bars.any():
        axis.errorbar(
            time[bars],
            data.value[rows][bars],
            yerr=sd[bars],
            fmt="none",
            ecolor=MUTED,
            elinewidth=0.8,
            zorder=2,
        )
    handles = [
        axis.scatter(
            time,
            data.value[rows],
            s=3 if many else 18,
            color=MUTED if many else INK,
            edgecolors="white",
            linewidths=0 if many else 0.5,
            zorder=3,
        ),
        axis.plot(time, prediction[rows], color=NETWORK, linewidth=1.8, zorder=4)[0],
    ]
    if np.isfinite(data.truth[rows]).any():
        handles.append(axis.plot(time, data.truth[rows], color=MECHANISTIC, linestyle="--", linewidth=1.3)[0])
    elif np.isfinite(data.published[rows]).any():
        handles.append(
            axis.plot(time, data.published[rows], color=MECHANISTIC, linestyle="--", linewidth=1.3)[0]
        )
    return handles


def _legend_names(data: FitData) -> list[str]:
    third = "values without noise" if data.simulated else "published prediction"
    return ["measurements", "prediction", third]


def plot_curves(path: Path, data: FitData, prediction: np.ndarray, curves: np.ndarray, title: str) -> None:
    """The time courses of some curves in one figure, with the truth or the published prediction."""
    columns = min(4, len(curves))
    rows = -(-len(curves) // columns)
    figure = Figure(figsize=(3.2 * columns, 2.4 * rows + 0.8), layout="constrained")
    axes = figure.subplots(rows, columns, squeeze=False)
    handles: list = []
    for axis, curve in zip(axes.ravel(), curves, strict=False):
        handles = _draw_curve(axis, data, prediction, int(curve))
        axis.set_title(data.curve_names[int(curve)], fontsize=7, color=INK, loc="left")
        axis.set_xlabel("time", fontsize=7, color=INK)
    for axis in axes.ravel()[len(curves) :]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    figure.legend(
        handles,
        _legend_names(data)[: len(handles)],
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=8,
    )
    save_figure(figure, path)


def plot_each_curve(
    directory: Path, data: FitData, prediction: np.ndarray, curves: np.ndarray | None = None
) -> int:
    """One file per curve in `directory`, named by the curve; all curves unless some are given.

    Returns:
        The number of files written.
    """
    chosen = np.arange(len(data.curve_names)) if curves is None else np.asarray(curves)
    for curve in chosen:
        figure = Figure(figsize=(4.6, 3.4), layout="constrained")
        axis = figure.subplots()
        handles = _draw_curve(axis, data, prediction, int(curve))
        name = data.curve_names[int(curve)]
        axis.set(xlabel="time", title=name)
        axis.title.set(fontsize=8, color=INK)
        figure.legend(
            handles,
            _legend_names(data)[: len(handles)],
            loc="outside lower center",
            ncols=3,
            frameon=False,
            fontsize=7,
        )
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)
        save_figure(figure, directory / f"{safe}.png")
    return len(chosen)
