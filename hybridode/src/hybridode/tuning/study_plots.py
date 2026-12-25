"""The figures of a study, written without being asked for: what is not drawn is not looked at.

One axis figure per sampled quantity and one for the arms (its values against the selection loss of the
trials, the failed trials marked on the upper margin). For a scientific quantity the figure has the
isolation curve: the lower envelope, the best trial of every value, and where the best trial was repeated
over seeds the equivalence band, the spread which a difference between two values has to exceed. Then the
learning curve of every trial, the unclipped gradient norm of every trial, and the learned error model
(the additive and proportional part of every observable) of every trial against the noise of the data.
"""

import csv
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, NullFormatter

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
from hybridode.setup.config import read_learning_config
from hybridode.tuning.learning_curve import checkpoint_losses
from hybridode.tuning.space import applicable, read_tuning_config
from hybridode.tuning.study import best_trial, read_study, trial_of

#: observables of one page of the figure of the error model
NOISE_PER_PAGE = 6


def plot_study(directory: Path, trial: int | None = None) -> list[Path]:
    """Writes the figures of a study into its directory and returns the paths.

    `axis-<quantity>.png` of every sampled quantity, `axis-arms.png` for a study with arms,
    `learning-curves.png`, `grad-norm.png` and `noise-parameters.png` (further pages `-02`, ...).

    Args:
        directory: The study.
        trial: The trial which the equivalence band and the dark line belong to, by default the best one;
            a round which chooses another trial than the lowest loss (numerics) names it.
    """
    study = read_study(directory)
    tuning = read_tuning_config(directory / "tuning.toml")
    band = _band(directory, study, trial)
    paths = []
    for parameter in applicable(tuning, study["variant"]):
        path = directory / f"axis-{parameter.key}.png"
        values = parameter.values

        def position(
            trial: dict, key: str = parameter.key, kind: str = parameter.kind, values: tuple = values
        ):
            value = trial["values"][key]
            return float(values.index(value)) if kind == "choice" else float(value)

        ticks = [str(value) for value in values] if parameter.kind == "choice" else None
        _plot_axis(
            path,
            study,
            parameter.key,
            position,
            ticks,
            log_x=parameter.kind == "log",
            isolation=parameter.role == "scientific",
            band=band,
        )
        paths.append(path)
    if tuning.arms:
        names = [arm.name for arm in tuning.arms]
        path = directory / "axis-arms.png"
        _plot_axis(
            path, study, "arm", lambda trial: float(names.index(trial["arm"])), names, False, True, band
        )
        paths.append(path)
    curves = directory / "learning-curves.png"
    _plot_curves(curves, directory, study)
    gradients = directory / "grad-norm.png"
    _plot_gradient_norm(gradients, directory, study, trial)
    return [*paths, curves, gradients, *_plot_noise(directory / "noise-parameters.png", directory, study)]


def _band(directory: Path, study: dict, trial: int | None) -> tuple[float, float, int] | None:
    """The mean, the standard deviation and the number of seeds of the repeated trial, if it was."""
    best = trial_of(study, trial)
    path = None if best is None else directory / f"repeat-{best['trial']:03d}.json"
    if path is None or not path.is_file():
        return None
    loss = json.loads(path.read_text())["select_loss"]
    if loss["n"] < 2 or loss["std"] is None:
        return None
    return loss["mean"], loss["std"], loss["n"]


def _plot_axis(
    path: Path,
    study: dict,
    key: str,
    position: Callable[[dict], float],
    ticks: list[str] | None,
    log_x: bool,
    isolation: bool,
    band: tuple[float, float, int] | None,
) -> None:
    """The selection loss of the trials against the values of one quantity.

    Args:
        path: The figure.
        study: The study.
        key: Name of the quantity, the label of the axis.
        position: The place of a trial on the axis.
        ticks: The labels of the places `0, 1, ...` of a quantity with levels, `None` for a number.
        log_x: The axis is logarithmic.
        isolation: Draw the lower envelope, the best trial of every value, which compares scientific values.
        band: The equivalence band, `(mean, std, seeds)` of the repeated best trial, or `None`.
    """
    figure = Figure(figsize=(5.2, 3.2), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    done = [trial for trial in study["trials"] if trial["status"] == "ok"]
    failed = [trial for trial in study["trials"] if trial["status"] == "failed"]
    axis.scatter(
        [position(trial) for trial in done],
        [trial["select_loss"] for trial in done],
        color=MUTED,
        s=18,
        alpha=0.7,
        label="finished",
    )
    if isolation and done:
        lowest: dict[float, float] = {}
        for trial in done:
            at = position(trial)
            lowest[at] = min(lowest.get(at, math.inf), trial["select_loss"])
        axis.plot(
            sorted(lowest),
            [lowest[at] for at in sorted(lowest)],
            color=NETWORK,
            marker="o",
            linewidth=1.6,
            markersize=4,
            label="lower envelope (best trial per value)",
        )
    if isolation and key != "arm" and done:
        best = [
            min((t for t in done if position(t) == at), key=lambda t: t["select_loss"])
            for at in sorted(lowest)
        ]
        paired = []
        for trial in best:
            directory = path.parent / f"trial-{trial['trial']:03d}"
            if (directory / "run.json").is_file() and (directory / "log.csv").is_file():
                paired.append((position(trial), *checkpoint_losses(directory)))
        if paired:
            objective = axis.twinx()
            objective.set_ylabel("training objective")
            for idx, label, color in ((1, "train", MECHANISTIC), (2, "validation", MUTED)):
                objective.plot(
                    [p[0] for p in paired], [p[idx] for p in paired], color=color, marker=".", label=label
                )
            objective.legend(loc="lower right", fontsize=6)
    if band is not None:
        mean, std, seeds = band
        axis.axhspan(
            mean - std,
            mean + std,
            color=NETWORK,
            alpha=0.18,
            linewidth=0,
            label=f"equivalence band (best trial, {seeds} seeds)",
        )
    if log_x:
        axis.set_xscale("log")
    if ticks is not None:
        axis.set_xticks(range(len(ticks)), ticks, rotation=20 if max(map(len, ticks)) > 8 else 0)
    losses = [trial["select_loss"] for trial in done]
    if losses and min(losses) > 0 and max(losses) / min(losses) > 20:
        axis.set_yscale("log")
    if failed:
        # failed trials have no loss: they sit on the upper edge, with the class of the failure
        axis.scatter(
            [position(trial) for trial in failed],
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
    axis.legend(frameon=False, fontsize=7, labelcolor=INK)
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


def _read_log(directory: Path, trial: dict) -> list[dict]:
    """The rows of `log.csv` of a trial which finished, none for a failed one."""
    log = directory / f"trial-{trial['trial']:03d}" / "log.csv"
    if trial["status"] != "ok" or not log.is_file():
        return []
    with log.open(newline="") as file:
        return list(csv.DictReader(file))


def _plot_gradient_norm(path: Path, directory: Path, study: dict, trial: int | None = None) -> None:
    """The norm of the gradient of the loss before clipping over the steps, a line per trial.

    A norm which grows with the steps or jumps by decades marks a stiff or unstable training which the
    loss alone does not show; the dark line is the best trial, or the chosen one.
    """
    figure = Figure(figsize=(5.2, 3.2), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    best = trial_of(study, trial)
    drawn = False
    for trial in study["trials"]:
        rows = _read_log(directory, trial)
        if not rows:
            continue
        drawn = True
        highlight = best is not None and trial["trial"] == best["trial"]
        axis.plot(
            [int(row["step"]) for row in rows],
            [float(row["grad_norm"]) for row in rows],
            color=INK if highlight else NETWORK,
            alpha=1.0 if highlight else 0.3,
            linewidth=1.6 if highlight else 0.8,
            zorder=3 if highlight else 2,
        )
    if drawn:
        axis.set_yscale("log")
    else:
        axis.text(0.5, 0.5, "no trial finished", ha="center", va="center", color=MECHANISTIC, fontsize=8)
    axis.set_xlabel("step", fontsize=8, color=INK)
    axis.set_ylabel("norm of the gradient before clipping", fontsize=8, color=INK)
    kind = "best" if best is None or best is best_trial(study) else "chosen"
    axis.set_title(
        f"{study['name']}: gradient norm (dark: {kind} trial)",
        fontsize=10,
        color=INK,
        loc="left",
    )
    save_figure(figure, path)


def _plot_noise(path: Path, directory: Path, study: dict) -> list[Path]:
    """The learned additive and proportional part of the error model of every trial against the data.

    One row per observable (`NOISE_PER_PAGE` of them to a page), the additive part left and the
    proportional part right, against the trial; the line is the noise of the data, which the error model
    of a trial with a fixed or bounded noise stays around and a free one can leave. Only the trials which
    train the error model (the loss `nll`) are drawn: for the others it stays at its start.
    """
    models: list[tuple[int, dict]] = []
    for trial in study["trials"]:
        run = directory / f"trial-{trial['trial']:03d}"
        if trial["status"] != "ok" or not (run / "metrics.json").is_file():
            continue
        if read_learning_config(run / "network.toml").training.loss == "nll":
            models.append((trial["trial"], json.loads((run / "metrics.json").read_text())["error_model"]))
    names = list(models[0][1]) if models else []
    written = []
    for page, rows in enumerate(pages(len(names), NOISE_PER_PAGE)):
        figure = Figure(figsize=(6.4, 1.8 * max(len(rows), 1) + 0.6), layout="constrained")
        axes = np.atleast_2d(figure.subplots(max(len(rows), 1), 2, squeeze=False))
        if not names:
            axes[0, 0].text(
                0.5,
                0.5,
                "no finished trial trains an error model (loss nll)",
                ha="center",
                va="center",
                color=MECHANISTIC,
                fontsize=8,
            )
        for row, k in enumerate(rows):
            name = names[k]
            for column, part in enumerate(("additive", "proportional")):
                axis = axes[row, column]
                style_axis(axis)
                axis.scatter(
                    [trial for trial, _ in models],
                    [model[name][part] for _, model in models],
                    color=NETWORK,
                    s=14,
                )
                data = models[0][1][name][f"{part}_data"]
                if data > 0:
                    axis.axhline(data, color=MECHANISTIC, linewidth=1.2)
                else:
                    axis.text(
                        0.02, 0.93, "noise of the data: 0", transform=axis.transAxes, va="top", fontsize=7
                    )
                axis.set_yscale("log")
                axis.yaxis.set_minor_formatter(NullFormatter())
                axis.xaxis.set_major_locator(MaxNLocator(integer=True))
                axis.set_title(f"{name}: {part}", fontsize=8, color=INK, loc="left")
                if row == len(rows) - 1:
                    axis.set_xlabel("trial", fontsize=8, color=INK)
        figure.suptitle("Data noise (orange for positive values)", fontsize=8, color=MUTED, x=0.01, ha="left")
        target = page_path(path, page)
        save_figure(figure, target)
        written.append(target)
    return written or [path]
