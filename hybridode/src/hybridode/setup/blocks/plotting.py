"""What the figures of the tuning and the evaluation share: the colors, the style of an axis, saving."""

from pathlib import Path

from matplotlib.figure import Figure

#: a figure with a row or a panel per observable shows at most this many; the others go to further pages,
#: so that a vector of 56 observables is drawn whole and every panel stays readable
PER_PAGE = 20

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


def pages(n: int, per_page: int = PER_PAGE) -> list[range]:
    """The indices `0..n-1` in pages of at most `per_page`; one empty page for none."""
    return [range(start, min(start + per_page, n)) for start in range(0, n, per_page)] or [range(0)]


def page_path(path: Path, page: int) -> Path:
    """The file of a page: the first keeps the name, the next ones are `<name>-02.png`, `<name>-03.png`."""
    return path if page == 0 else path.with_name(f"{path.stem}-{page + 1:02d}{path.suffix}")
