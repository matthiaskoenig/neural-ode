"""The learning curve over the amount of data: does the model need more data or more capacity?

The best trial of a study is trained again on a growing share of the training patients, with several
seeds each, and the loss on the training and on the validation patients is read at the checkpoint.
Two readings are possible. If the validation loss is far above the training loss and the gap shrinks
as the number of patients grows, the model varies with the sample (variance) and more data helps. If
both are high and the curves are flat, the model cannot fit even what it sees (bias) and more data
does not help, a larger or different network might.

It is a diagnosis of a configuration and no number to report. The patients which a share leaves out are
not used at all: the scaling is fitted to, and the loss computed on, the patients which remain, the
validation patients are the same in every share, and the test patients are not used. The shares are
nested, so a larger one contains every smaller one.
"""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from hybridode.data.config import read_data_config
from hybridode.data.dataset import TRAIN
from hybridode.data.io import dataset
from hybridode.setup.config import override_learning_config, read_learning_config
from hybridode.setup.runs import new_run, update_record
from hybridode.shared.plotting import INK, MECHANISTIC, NETWORK, save_figure, style_axis
from hybridode.tuning.space import read_tuning_config
from hybridode.tuning.study import best_trial, read_study, run_trial

#: the label of a training patient which a share leaves out
UNUSED = "unused"


def share_of_training(panel_split: np.ndarray, share: float) -> np.ndarray:
    """The split of a panel with the first `share` of its training patients kept and the rest unused.

    Raises:
        ValueError: `share` is not in (0, 1] or keeps fewer than two training patients.
    """
    if not 0 < share <= 1:
        raise ValueError(f"the share of the training patients must be in (0, 1], not {share}")
    training = np.flatnonzero(panel_split == TRAIN)
    keep = round(share * len(training))
    if keep < 2:
        raise ValueError(f"a share of {share} keeps {keep} of {len(training)} training patients")
    split = panel_split.astype(f"<U{max(len(UNUSED), panel_split.dtype.itemsize // 4)}")
    split[training[keep:]] = UNUSED
    return split


def _training_loss(directory: Path) -> float:
    """The loss on the training patients which the run used, at the step of its checkpoint."""
    step = json.loads((directory / "run.json").read_text())["checkpoint"]["step"]
    with (directory / "log.csv").open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if int(row["step"]) == step]
    return float(rows[-1]["train"])


def _spread(values: list[float]) -> dict[str, float | None]:
    array = np.asarray(values)
    return {
        "mean": float(array.mean()) if len(array) else None,
        "std": float(array.std(ddof=1)) if len(array) > 1 else None,
    }


def learning_curve(
    directory: Path, shares: tuple[float, ...] = (0.25, 0.5, 1.0), n_seeds: int = 2, trial: int | None = None
) -> dict:
    """Trains a trial of a study on growing shares of the training patients, `learning-curve-<trial>.json`.

    The runs are in `learning-curve-<trial>/share-<share>/seed-<seed>`, with the configuration of the
    trial and the time limit of the study.

    Args:
        directory: The study.
        shares: The shares of the training patients, increasing; the last one is normally 1.
        n_seeds: Runs per share, with the seeds `0` to `n_seeds - 1`.
        trial: The trial, by default the best one of the study.

    Returns:
        The `trial` and one entry per share in `points`: `share`, `n_train`, `train_loss`,
        `valid_loss` and `select_loss` of the runs which finished as `mean` and `std` (of the
        sample) over the seeds, and `failed`, the number of runs which did not finish. The loss is the
        one the network was trained with.

    Raises:
        ValueError: No trial of the study finished and none is named, or the shares are not increasing.
    """
    if list(shares) != sorted(set(shares)):
        raise ValueError(f"the shares must be increasing, not {shares}")
    study = read_study(directory)
    chosen = best_trial(study) if trial is None else study["trials"][trial]
    if chosen is None:
        raise ValueError("no trial of the study finished")
    index = chosen["trial"]
    data = read_data_config(directory / f"trial-{index:03d}" / "data.toml")
    base = read_learning_config(directory / f"trial-{index:03d}" / "network.toml")
    time_limit = read_tuning_config(directory / "tuning.toml").time_limit
    panel = dataset(data)
    points = []
    for share in shares:
        reduced = replace(panel, split=share_of_training(panel.split, share))
        runs = []
        for seed in range(n_seeds):
            learning = override_learning_config(base, {"training.seed": seed})
            run = new_run(
                data,
                learning,
                study["variant"],
                study["output"],
                directory / f"learning-curve-{index:03d}" / f"share-{share:g}" / f"seed-{seed}",
            )
            update_record(run, study=study["name"], trial=index, share=share, learning_curve_seed=seed)
            entry = run_trial(run, data, learning, reduced, study["variant"], study["output"], time_limit)
            if entry["status"] == "ok":
                entry["train_loss"] = _training_loss(run)
            runs.append(entry)
        done = [run for run in runs if run["status"] == "ok"]
        points.append(
            {
                "share": share,
                "n_train": int((reduced.split == TRAIN).sum()),
                "failed": len(runs) - len(done),
                **{
                    key: _spread([run[key] for run in done])
                    for key in ("train_loss", "valid_loss", "select_loss")
                },
            }
        )
    result = {"trial": index, "seeds": list(range(n_seeds)), "points": points}
    (directory / f"learning-curve-{index:03d}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def plot_learning_curve(path: Path, result: dict, title: str = "") -> None:
    """The loss on the training and on the validation patients over the number of training patients."""
    figure = Figure(figsize=(5.2, 3.2), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    points = [point for point in result["points"] if point["train_loss"]["mean"] is not None]
    n = [point["n_train"] for point in points]
    for key, color, label in (
        ("train_loss", NETWORK, "training patients"),
        ("valid_loss", MECHANISTIC, "validation patients"),
    ):
        mean = [point[key]["mean"] for point in points]
        spread = [point[key]["std"] or 0.0 for point in points]
        axis.errorbar(n, mean, yerr=spread, color=color, linewidth=1.8, marker="o", markersize=3, label=label)
    axis.set_xlabel("training patients", fontsize=8, color=INK)
    axis.set_ylabel("loss at the checkpoint", fontsize=8, color=INK)
    axis.legend(frameon=False, fontsize=8, labelcolor=INK)
    if title:
        axis.set_title(title, fontsize=10, color=INK, loc="left")
    save_figure(figure, path)
