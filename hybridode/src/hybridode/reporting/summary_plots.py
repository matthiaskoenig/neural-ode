"""The figure which only the summary report has: the error on the three parts of the split over the seeds."""

from pathlib import Path

from matplotlib.figure import Figure

from hybridode.data.dataset import TEST, TRAIN, VALID
from hybridode.setup.blocks.plotting import (
    INK,
    MUTED,
    NETWORK,
    page_path,
    pages,
    save_figure,
    style_axis,
)

MEASURE = "nrmse_truth"
#: panels per row, so that a page of 20 observables is four rows of five and stays readable
COLUMNS = 5


def plot_splits(path: Path, summary: dict, title: str = "") -> None:
    """The normalized error against the truth on the training, validation and test patients.

    A point is the mean over the final runs and its bar the standard deviation over them. The training
    and validation patients are optimistic, because the setting was chosen on them, so a test error
    above them is the cost of that choice and a spread which is large against the gap says that the
    seeds, not the choice, decide.

    Every observable has a panel of its own, however many there are: a page holds at most `PER_PAGE` of
    them in rows of `COLUMNS`, the others go to further pages (`page_path`), so that a panel of a vector of
    56 observables is as large as a panel of two.

    Args:
        path: The file to write; more observables than a page holds go to further pages.
        summary: The result of `evaluation.summary.summarize`.
        title: Title of the figure.
    """
    names = list(summary["observables"])
    for page, shown in enumerate(pages(len(names))):
        columns = min(len(shown), COLUMNS)
        rows = -(-len(shown) // columns)
        figure = Figure(figsize=(2.6 * columns + 0.6, 3.2 * rows), layout="constrained")
        axes = figure.subplots(rows, columns, squeeze=False)
        for axis in axes.flat[len(shown) :]:
            axis.set_visible(False)
        for axis, name in zip(axes.flat, [names[k] for k in shown], strict=False):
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
        for axis in axes[:, 0]:
            axis.set_ylabel("normalized RMSE against the truth", fontsize=8, color=INK)
        heading = title or "error on the parts of the split"
        figure.suptitle(heading, fontsize=10, color=INK, x=0.02, ha="left")
        save_figure(figure, page_path(path, page))
