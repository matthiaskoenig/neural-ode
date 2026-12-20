"""The figures of the fit of the mechanistic model: how it converged and what the data say.

`traces` and `waterfall` show whether the multistart converged, `profiles` the identifiability, `cost_bar`
which mapping the fit pays for, and `recovery` (simulated data only) whether the parameters which generated
the data were found.
"""

from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure

from hybridode.data.fitdata import FitData
from hybridode.mechanistic.identifiability import Profile, classify, threshold
from hybridode.mechanistic.optimize import FitResult
from hybridode.shared.fit_metrics import COST_KINDS, residuals
from hybridode.shared.plotting import INK, MECHANISTIC, MUTED, NETWORK, save_figure, style_axis


def plot_traces(path: Path, result: FitResult, title: str) -> None:
    """The cost of every run over its iterations. Runs which end at the same cost found the same optimum."""
    figure = Figure(figsize=(6.5, 4.2), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    colors = colormaps["viridis"](np.linspace(0, 0.9, len(result.runs)))
    for color, run in zip(colors, result.runs, strict=True):
        axis.plot(range(1, len(run.trace) + 1), run.trace, color=color, linewidth=1.3)
    axis.set(yscale="log")
    axis.set_xlabel("iteration", fontsize=9, color=INK)
    axis.set_ylabel("cost", fontsize=9, color=INK)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)


def plot_waterfall(path: Path, result: FitResult, title: str) -> None:
    """The final cost of the runs, ordered. A flat plateau at the left is the optimum found repeatedly."""
    costs = np.sort([run.cost for run in result.runs])
    figure = Figure(figsize=(6.5, 4.2), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    axis.plot(range(1, len(costs) + 1), costs, "o-", color=NETWORK, markersize=5, linewidth=1.2)
    axis.set(yscale="log")
    axis.set_xlabel("run, ordered by cost", fontsize=9, color=INK)
    axis.set_ylabel("final cost", fontsize=9, color=INK)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)


def _draw_profile(axis, prof: Profile, log: bool, name: str | None = None) -> None:
    """One profile with its threshold, its confidence interval and the optimum."""
    style_axis(axis)
    value, cost_min = prof.optimum
    level = cost_min + threshold()
    axis.plot(prof.values, prof.costs, "o-", color=NETWORK, markersize=3, linewidth=1.2)
    axis.axhline(level, color=MECHANISTIC, linestyle="--", linewidth=1.0)
    axis.axvline(value, color=MUTED, linewidth=0.8)
    interval = classify(prof, log)
    for end in (interval["ci_lower"], interval["ci_upper"]):
        if end is not None:
            axis.axvline(end, color=MECHANISTIC, linestyle=":", linewidth=1.0)
    if log:
        axis.set_xscale("log")
    axis.set_title(f"{name or prof.name}: {interval['identifiability']}", fontsize=7, color=INK, loc="left")
    axis.set_xlabel(prof.name, fontsize=7, color=INK)
    axis.set_ylabel("cost", fontsize=7, color=INK)


def plot_profiles(path: Path, profiles: list[Profile], log: list[bool], title: str) -> None:
    """The profile likelihood of every parameter: the cost with it fixed and the others optimized.

    A profile which crosses the dashed threshold on both sides gives a finite confidence interval; one which
    stays below it towards a bound is practically non-identifiable; a flat one is structurally so.
    """
    columns = min(4, len(profiles))
    rows = -(-len(profiles) // columns)
    figure = Figure(figsize=(3.4 * columns, 2.6 * rows + 0.6), layout="constrained")
    axes = figure.subplots(rows, columns, squeeze=False)
    for axis, prof, is_log in zip(axes.ravel(), profiles, log, strict=False):
        _draw_profile(axis, prof, is_log)
    for axis in axes.ravel()[len(profiles) :]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)


def plot_each_profile(directory: Path, profiles: list[Profile], log: list[bool]) -> None:
    """One file `profile_<parameter>.png` per parameter."""
    for prof, is_log in zip(profiles, log, strict=True):
        figure = Figure(figsize=(4.4, 3.2), layout="constrained")
        _draw_profile(figure.subplots(), prof, is_log)
        save_figure(figure, directory / f"profile_{prof.name}.png")


def plot_cost_bar(path: Path, data: FitData, prediction: np.ndarray, title: str) -> None:
    """The cost of every mapping of the training curves, as a bar, sorted: which curves the fit pays for."""
    weighted = residuals(data, prediction).weighted
    rows = data.kind_points(*COST_KINDS, "all")
    cost = np.zeros(len(data.mappings))
    np.add.at(cost, data.point_mapping[rows], 0.5 * np.nan_to_num(weighted[rows]) ** 2)
    order = np.argsort(cost)[::-1]
    order = order[cost[order] > 0]
    names = [f"{data.labels[data.mapping_label[m]]} | {data.mappings[m]}" for m in order]
    figure = Figure(figsize=(max(7.0, 0.18 * len(order) + 2), 5.0), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    axis.bar(range(len(order)), cost[order], color=NETWORK, edgecolor=INK, linewidth=0.3)
    axis.set_xticks(range(len(order)), names, rotation=90, fontsize=5 if len(order) > 60 else 7)
    axis.set_ylabel("cost of the mapping", fontsize=9, color=INK)
    figure.suptitle(f"{title}: total cost {cost.sum():.4g}", fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)


def plot_recovery(path: Path, rows: list[dict], title: str) -> None:
    """The estimate of every parameter against the value which generated the data, with its interval.

    On the diagonal the parameter was found. Only for simulated data, where the truth is known.
    """
    figure = Figure(figsize=(5.2, 5.0), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    truth = np.array([r["truth"] for r in rows])
    estimate = np.array([r["estimate"] for r in rows])
    low = np.array([r["ci_lower"] for r in rows], dtype=float)
    high = np.array([r["ci_upper"] for r in rows], dtype=float)
    limits = (min(truth.min(), estimate.min()) / 2, max(truth.max(), estimate.max()) * 2)
    axis.plot(limits, limits, color="black", linewidth=1.0)
    axis.errorbar(
        truth,
        estimate,
        yerr=[np.clip(estimate - low, 0, None), np.clip(high - estimate, 0, None)],
        fmt="o",
        color=NETWORK,
        ecolor=MUTED,
        capsize=2,
        markersize=5,
    )
    for row in rows:
        axis.annotate(row["parameter"], (row["truth"], row["estimate"]), fontsize=6, color=INK, xytext=(4, 4),
                      textcoords="offset points")  # fmt: skip
    axis.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
    axis.set_xlabel("value which generated the data", fontsize=9, color=INK)
    axis.set_ylabel("estimate with 95 % interval (Fisher information)", fontsize=9, color=INK)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)
