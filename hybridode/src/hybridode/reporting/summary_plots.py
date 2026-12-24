"""The figure which only the summary report has: the error on the three parts of the split over the seeds."""

from pathlib import Path

from matplotlib.figure import Figure

from hybridode.data.dataset import TEST, TRAIN, VALID
from hybridode.setup.blocks.plotting import INK, MUTED, NETWORK, save_figure, style_axis

MEASURE = "nrmse_truth"


def plot_splits(path: Path, summary: dict, title: str = "") -> None:
    """The normalized error against the truth on the training, validation and test patients.

    A point is the mean over the final runs and its bar the standard deviation over them. The training
    and validation patients are optimistic, because the setting was chosen on them, so a test error
    above them is the cost of that choice and a spread which is large against the gap says that the
    seeds, not the choice, decide.

    Args:
        path: The file to write.
        summary: The result of `evaluation.summary.summarize`.
        title: Title of the figure.
    """
    names = list(summary["observables"])
    figure = Figure(figsize=(2.6 * len(names) + 0.6, 3.2), layout="constrained")
    axes = figure.subplots(1, len(names), squeeze=False)[0]
    for axis, name in zip(axes, names, strict=True):
        style_axis(axis)
        entries = [
            summary["evaluation"].get(f"{part}.observables.{name}.{MEASURE}")
            if part != TEST
            else summary["observables"][name].get(MEASURE)
            for part in (TRAIN, VALID, TEST)
        ]
        for k, entry in enumerate(entries):
            if entry is None or entry["mean"] != entry["mean"]:
                continue
            color = NETWORK if k == 2 else MUTED
            axis.errorbar(
                k, entry["mean"], yerr=entry["std"], color=color, marker="o", markersize=5, capsize=3
            )
        axis.set_xticks(
            range(3), ["train\n(optimistic)", "valid\n(optimistic)", "test"], fontsize=7, color=INK
        )
        axis.set_xlim(-0.5, 2.5)
        axis.set_title(name, fontsize=9, color=INK, loc="left")
    axes[0].set_ylabel("normalized RMSE against the truth", fontsize=8, color=INK)
    figure.suptitle(title or "error on the parts of the split", fontsize=10, color=INK, x=0.02, ha="left")
    save_figure(figure, path)
