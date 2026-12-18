"""The figures of a study, written without being asked for: what is not drawn is not looked at.

One figure per sampled quantity (its values against the selection loss of the trials, the failed
trials marked) and one with the learning curve of every trial.
"""

import csv
import math
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from hybridode.shared.plotting import INK, MECHANISTIC, MUTED, NETWORK, save_figure, style_axis
from hybridode.tuning.space import read_tuning_config
from hybridode.tuning.study import read_study


def plot_study(directory: Path) -> list[Path]:
    """Writes `axis-<quantity>.png` of every sampled quantity and `learning-curves.png`; returns the paths."""
    study = read_study(directory)
    tuning = read_tuning_config(directory / "tuning.toml")
    paths = []
    for parameter in tuning.space:
        path = directory / f"axis-{parameter.key}.png"
        _plot_axis(path, study, parameter.key, parameter.kind, parameter.values)
        paths.append(path)
    path = directory / "learning-curves.png"
    _plot_curves(path, directory, study)
    return [*paths, path]


def _plot_axis(path: Path, study: dict, key: str, kind: str, values: tuple) -> None:
    """The selection loss of the trials against the values of one quantity."""
    figure = Figure(figsize=(5.2, 3.2), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)

    def position(value: object) -> float:
        return float(values.index(value)) if kind == "choice" else float(value)

    done = [trial for trial in study["trials"] if trial["status"] == "ok"]
    failed = [trial for trial in study["trials"] if trial["status"] == "failed"]
    axis.scatter(
        [position(trial["values"][key]) for trial in done],
        [trial["select_loss"] for trial in done],
        color=NETWORK,
        s=22,
        label="finished",
    )
    if kind == "log":
        axis.set_xscale("log")
    if kind == "choice":
        axis.set_xticks(range(len(values)), [str(value) for value in values])
    losses = [trial["select_loss"] for trial in done]
    if losses and min(losses) > 0 and max(losses) / min(losses) > 20:
        axis.set_yscale("log")
    if failed:
        # failed trials have no loss: they sit on the upper edge, with the class of the failure
        axis.scatter(
            [position(trial["values"][key]) for trial in failed],
            [1.0] * len(failed),
            transform=axis.get_xaxis_transform(),
            color=MECHANISTIC,
            marker="x",
            s=26,
            clip_on=False,
            label="failed: " + ", ".join(sorted({trial["failure"] for trial in failed})),
        )
    axis.set_xlabel(key, fontsize=8, color=INK)
    axis.set_ylabel("selection loss on the validation patients", fontsize=8, color=INK)
    axis.legend(frameon=False, fontsize=8, labelcolor=INK)
    axis.set_title(f"{study['name']}: {key}", fontsize=10, color=INK, loc="left")
    save_figure(figure, path)


def _plot_curves(path: Path, directory: Path, study: dict) -> None:
    """The loss of the training and of the validation patients over the steps, one panel per trial."""
    trials = study["trials"]
    columns = min(4, len(trials))
    rows = math.ceil(len(trials) / columns)
    figure = Figure(figsize=(2.6 * columns, 2.1 * rows), layout="constrained")
    axes = np.atleast_1d(figure.subplots(rows, columns, squeeze=False)).ravel()
    for axis, trial in zip(axes, trials, strict=False):
        style_axis(axis)
        axis.set_title(f"trial {trial['trial']}", fontsize=8, color=INK, loc="left")
        log = directory / f"trial-{trial['trial']:03d}" / "log.csv"
        if trial["status"] == "failed" or not log.is_file():
            axis.text(
                0.5,
                0.5,
                f"failed: {trial['failure']}",
                ha="center",
                va="center",
                color=MECHANISTIC,
                fontsize=8,
            )
            axis.set_xticks([])
            axis.set_yticks([])
            continue
        with log.open(newline="") as file:
            rows_of_log = list(csv.DictReader(file))
        steps = [int(row["step"]) for row in rows_of_log]
        axis.plot(steps, [float(row["train"]) for row in rows_of_log], color=NETWORK, linewidth=1.2)
        axis.plot(steps, [float(row["valid"]) for row in rows_of_log], color=MECHANISTIC, linewidth=1.2)
    for axis in axes[len(trials) :]:
        axis.set_visible(False)
    figure.text(
        0.01, 0.995, "blue: training patients, orange: validation patients", fontsize=7, color=MUTED, va="top"
    )
    save_figure(figure, path)
