"""What the figures of the tuning and the evaluation share: the colors, the style of an axis, saving."""

from pathlib import Path

from matplotlib.figure import Figure

NETWORK = "#2a78d6"
MECHANISTIC = "#eb6834"
INK = "#3d3d3a"
MUTED = "#8a8980"
GRID = "#e4e3dc"


def style_axis(axis) -> None:
    """The look of the axes of all figures."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=7, length=3)
    axis.grid(color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


def save_figure(figure: Figure, path: Path) -> None:
    """Writes a figure, with the directory if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, facecolor="white")
