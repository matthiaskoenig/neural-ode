"""The figures of the goodness of fit, in the layout of the report of a fit of a published model.

Four figures, for any model and any data (`FitData`), and a fifth which needs no model, the time courses of
the measurements themselves (`plot_time_courses`). The four are the prediction against the measurement, the
agreement of the two as a ratio (Bland-Altman), the weighted residuals per mapping, and the time
course of single curves. One panel per kind of curve, one colour per study or dose group. With many
points a scatter figure shows a random subset, with a fixed seed and the number in the title.
"""

from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from hybridode.data.fitdata import FitData, residuals
from hybridode.evaluation.fit_metrics import FitTables, agreement
from hybridode.evaluation.protocol import default_protocol
from hybridode.setup.blocks.plotting import (
    GRID,
    INK,
    MECHANISTIC,
    MUTED,
    NETWORK,
    page_path,
    pages,
    save_figure,
    style_axis,
)

#: points of a scatter panel above which a random subset is drawn
MAX_SCATTER = 20_000
#: with more labels than this the legend would cover the figure
MAX_LEGEND = 40
TWOFOLD = "#8b1a1a"
LIMIT = 1.96  # limits of agreement, in standard deviations
#: colours of the observables which share an axis; neighbours stay apart for colour-blind readers
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
#: inputs of a patient which the title of its time courses names; a full parameter vector would not fit
MAX_INPUTS = 6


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
            fold = max(default_protocol().layer1.fold_factors)
            width = max(default_protocol().layer1.coverage_sd)
            text = _box(
                _row(tables, data.kinds[kind]),
                (
                    ("R2", "R2"),
                    ("NRMSE", "NRMSE"),
                    ("RMSE_w", "RMSE_w"),
                    ("GMFE", "GMFE"),
                    ("AFE", "AFE"),
                    (f"{fold:g}-fold %", f"within_{fold:g}fold"),
                    (f"{width:g} SD %", f"within_{width:g}sd"),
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


def select_runs(data: FitData, n: int, kind: str | None = None) -> np.ndarray:
    """`n` simulations of the data, spread over what is set first, as the columns of a figure of curves.

    A simulation is a synthetic patient or a treatment group of a study; they are ordered by the first value
    which is set at their start, which is the dose for a synthetic patient. Only those with a curve of
    the kind are taken, all of them if there are fewer than `n`; the number of observables is never
    limited, a figure of time courses has all of them as rows.

    Args:
        data: The data.
        n: How many simulations.
        kind: Kind of the curves which count (`training`, `test`, ...), any by default.
    """
    with_curves = (
        data.curve_run if kind is None else data.curve_run[data.curve_kind == data.kinds.index(kind)]
    )
    runs = np.unique(with_curves)
    first = [next(iter(data.runs[r].changes.values()), 0.0) for r in runs]
    runs = runs[np.argsort(first, kind="stable")]
    return runs[np.linspace(0, len(runs) - 1, min(n, len(runs))).round().astype(int)]


def _draw_curve(axis, data: FitData, prediction: np.ndarray, curve: int, alpha: float = 1.0) -> list:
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
            alpha=alpha,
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
            alpha=alpha,
            zorder=3,
        ),
        axis.plot(time, prediction[rows], color=NETWORK, linewidth=1.8, alpha=alpha, zorder=4)[0],
    ]
    if np.isfinite(data.truth[rows]).any():
        handles.append(
            axis.plot(time, data.truth[rows], color=MECHANISTIC, linestyle="--", linewidth=1.3, alpha=alpha)[
                0
            ]
        )
    elif np.isfinite(data.published[rows]).any():
        handles.append(
            axis.plot(
                time, data.published[rows], color=MECHANISTIC, linestyle="--", linewidth=1.3, alpha=alpha
            )[0]
        )
    return handles


def _legend_names(data: FitData) -> list[str]:
    third = "values without noise" if data.simulated else "published prediction"
    return ["measurements", "prediction", third]


def _run_label(data: FitData, run: int) -> str:
    """The name of a simulation in a title: what is set at its start, the dose first."""
    changes = ", ".join(f"{name} {value:.3g}" for name, value in list(data.runs[run].changes.items())[:2])
    return f"run {run}" + (f": {changes}" if changes else "")


def plot_curve_grid(path: Path, data: FitData, prediction: np.ndarray, runs: np.ndarray, title: str) -> None:
    """The time courses of some simulations in one figure: a row per observable, a column per simulation.

    Every observable of the data is a row, whatever their number; only the number of columns is chosen
    (`select_runs`). A cell stays empty where the simulation has no curve of that observable, which is
    the usual case for the treatment groups of studies.

    Args:
        path: File of the figure.
        data: The data.
        prediction: Prediction of every point of `data`.
        runs: Indices in `data.runs` of the columns.
        title: Title of the figure.
    """
    n_columns = len(runs)
    for page, shown in enumerate(pages(len(data.observables))):
        n_rows = len(shown)
        figure = Figure(figsize=(2.6 * n_columns + 0.8, 1.9 * n_rows + 1.0), layout="constrained")
        axes = figure.subplots(n_rows, n_columns, squeeze=False)
        handles: list = []
        for j, run in enumerate(runs):
            axes[0, j].set_title(_run_label(data, int(run)), fontsize=7, color=INK, loc="left")
            for i, k in enumerate(shown):
                axis = axes[i, j]
                style_axis(axis)
                for curve in np.flatnonzero((data.curve_run == run) & (data.curve_observable == k)):
                    handles = _draw_curve(axis, data, prediction, int(curve))
                if j == 0:
                    axis.set_ylabel(list(data.observables)[k], fontsize=7, color=INK)
                if i == n_rows - 1:
                    axis.set_xlabel("time", fontsize=7, color=INK)
        figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
        if handles:
            figure.legend(
                handles,
                _legend_names(data)[: len(handles)],
                loc="outside lower center",
                ncols=3,
                frameon=False,
                fontsize=8,
            )
        save_figure(figure, page_path(path, page))


def runs_with_most_observables(data: FitData, n: int) -> np.ndarray:
    """`n` simulations with the most measured observables, from different studies as long as there are any.

    The treatment groups of studies measure different things, many of them a single one, which shows
    nothing of how the quantities of a group move together.
    """
    runs = np.unique(data.curve_run)
    measured = [len(np.unique(data.curve_observable[data.curve_run == run])) for run in runs]
    runs = runs[np.argsort(-np.asarray(measured), kind="stable")]
    labels = [_label_of_run(data, run) for run in runs]
    first = np.asarray([label not in labels[:i] for i, label in enumerate(labels)], dtype=bool)
    return np.concatenate([runs[first], runs[~first]])[:n]


def _label_of_run(data: FitData, run: int) -> str:
    """The study or the group of a simulation."""
    curve = np.flatnonzero(data.curve_run == run)[0]
    return data.labels[data.mapping_label[data.curve_mapping[curve]]]


def plot_time_courses(
    path: Path, data: FitData, runs: np.ndarray, title: str, normalize: bool = True
) -> None:
    """The measurements before any model: a panel per simulation with all its observables over the time.

    Points are the measurements, with their standard deviation where a study gives one. The line of
    simulated data is the truth, the values without noise. The truth of a study is not known: there a thin
    dashed line joins the measurements, to guide the eye only. An observable keeps its colour in every
    panel, and one which a simulation does not measure is absent from it.

    Args:
        path: File of the figure; more observables than colours go to further pages.
        data: The data.
        runs: Indices in `data.runs` of the panels.
        title: Title of the figure.
        normalize: Whether every observable is divided by its maximum in the panel, which its legend
            names, for observables of different units. Otherwise the panels share one axis in the units.
    """
    measured = np.unique(data.curve_observable[np.isin(data.curve_run, runs)])
    for page, shown in enumerate(pages(len(measured), len(SERIES))):
        figure = Figure(figsize=(3.2 * len(runs) + 0.4, 3.9), layout="constrained")
        axes = figure.subplots(1, len(runs), sharey=True, squeeze=False)[0]
        for axis, run in zip(axes, runs, strict=True):
            style_axis(axis)
            for color, k in zip(SERIES, measured[shown], strict=False):
                curves = np.flatnonzero((data.curve_run == run) & (data.curve_observable == k))
                if len(curves):
                    _draw_observable(axis, data, curves, color, data.observables[k], normalize)
            axis.set_title(_course_title(data, int(run)), fontsize=8, color=INK, loc="left")
            axis.set_xlabel("time", fontsize=8, color=INK)
            if axis.lines:
                axis.legend(
                    fontsize=7,
                    frameon=False,
                    labelcolor=INK,
                    loc="upper center",
                    ncols=2,
                    bbox_to_anchor=(0.5, -0.16),
                )
        axes[0].set_ylabel("value / maximum" if normalize else "value", fontsize=8, color=INK)
        line = "line: values without noise" if data.simulated else "dashed line: joins the measurements"
        figure.suptitle(f"{title}\npoints: measurements, {line}", fontsize=9, color=INK, x=0.01, ha="left")
        save_figure(figure, page_path(path, page))


def _course_title(data: FitData, run: int) -> str:
    """The study of a treatment group and its dose, or the initial values and the inputs of a patient."""
    if not data.simulated:
        return f"{_label_of_run(data, run)}\n{_run_label(data, run)}"
    inputs = [f"{name} {value:.3g}" for name, value in data.runs[run].inputs.items()]
    if len(inputs) > MAX_INPUTS:
        inputs = [*inputs[:MAX_INPUTS], "..."]
    lines = [", ".join(inputs[k : k + 3]) for k in range(0, len(inputs), 3)]
    return "\n".join([_run_label(data, run), *lines])


def _draw_observable(axis, data: FitData, curves: np.ndarray, color: str, name: str, normalize: bool) -> None:
    """The curves of one observable of one simulation, a study can have several, on one scale."""
    line = data.truth if data.simulated else data.value
    largest = float(np.abs(line[np.isin(data.curve, curves)]).max())
    scale = largest if normalize and largest > 0 else 1.0
    label = f"{name} (max {largest:.3g})" if normalize else name
    for curve in curves:
        rows = np.flatnonzero(data.curve == curve)
        rows = rows[np.argsort(data.time[rows], kind="stable")]
        time, value = data.time[rows], data.value[rows] / scale
        many = len(rows) > 60
        if not data.simulated:
            sd = np.where(np.isfinite(data.sd[rows]), data.sd[rows], 0.0) / scale
            axis.errorbar(time, value, yerr=sd, fmt="none", ecolor=color, elinewidth=0.8, alpha=0.5)
        axis.scatter(
            time, value, s=3 if many else 14, color=color, alpha=0.35 if many else 0.8, linewidths=0, zorder=2
        )
        style = {"linewidth": 1.8} if data.simulated else {"linewidth": 0.8, "linestyle": "--"}
        axis.plot(time, line[rows] / scale, color=color, label=label, zorder=3, **style)
        label = "_nolegend_"


def plot_each_mapping(directory: Path, data: FitData, prediction: np.ndarray) -> int:
    """One file per mapping in `directory`, named by the mapping, as the report of 0.7.0 has them.

    A mapping is the series of a study or the observable of a dose group: its curves are drawn in one
    axis, the more transparent the more there are. The study or the dose group is in the title and the
    file name, so that a figure can be traced back.

    Returns:
        The number of files written, which is the number of mappings with a curve.
    """
    written = 0
    for mapping, name in enumerate(data.mappings):
        curves = np.flatnonzero(data.curve_mapping == mapping)
        if not len(curves):
            continue
        figure = Figure(figsize=(4.6, 3.4), layout="constrained")
        axis = figure.subplots()
        alpha = float(np.clip(6 / len(curves), 0.15, 1.0))
        handles = []
        for curve in curves:
            handles = _draw_curve(axis, data, prediction, int(curve), alpha)
        label = data.labels[int(data.mapping_label[mapping])]
        axis.set(xlabel="time", title=f"{label}: {name} ({len(curves)} curves)")
        axis.title.set(fontsize=8, color=INK)
        figure.legend(
            handles,
            _legend_names(data)[: len(handles)],
            loc="outside lower center",
            ncols=3,
            frameon=False,
            fontsize=7,
        )
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in f"{label}--{name}")
        save_figure(figure, directory / f"{written:03d}-{safe}.png")
        written += 1
    return written
