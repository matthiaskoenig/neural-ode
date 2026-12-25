"""What the parts of a report share: how numbers, spreads, figures and paths are written."""

from dataclasses import dataclass
from pathlib import Path

from hybridode.data.io import runs_dir


@dataclass(frozen=True)
class ReportFigure:
    """A figure which lies next to a report.

    Attributes:
        file: The name of its file in the folder of the report.
        title: Its title.
        description: How to read it; empty where the title says it.
        section: The family it is shown under, a key of `evaluation.protocol.FIGURE_SECTIONS`, or empty.
    """

    file: str
    title: str
    description: str = ""
    section: str = ""


def number(value: float | None, spec: str) -> str:
    """A number in a format specification, empty where it is missing or `nan`; `d` shows a whole number."""
    return "" if value is None or value != value else format(value, ".0f" if spec == "d" else spec)


def spread(entry: dict | None, spec: str) -> str:
    """`mean +- std` of a spread of `summarize`, the mean alone for one run, empty where it does not apply."""
    if entry is None or number(entry["mean"], spec) == "":
        return ""
    if number(entry["std"], spec.lstrip("+")) == "":
        return number(entry["mean"], spec)
    return f"{number(entry['mean'], spec)} +- {number(entry['std'], spec.lstrip('+'))}"


def show(value: object) -> str:
    """A value of a configuration."""
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def images(figures: list[ReportFigure]) -> list[str]:
    """Markdown for figures which lie next to the report: the image, its title and how to read it."""
    lines: list[str] = []
    for figure in figures:
        text = f"**{figure.title}.** {figure.description}".rstrip()
        lines += [f"![{figure.title}]({figure.file})", "", text, ""]
    return lines


def demoted(text: str, levels: int = 2) -> list[str]:
    """The lines of a markdown text with its headings lower, so they sit below ours."""
    return [f"{'#' * levels}{line}" if line.startswith("#") else line for line in text.splitlines()]


def where(path: Path) -> str:
    """A path relative to the runs folder where it lies in it, so that the report names no machine."""
    try:
        return str(path.resolve().relative_to(runs_dir().resolve()))
    except ValueError:
        return str(path)


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """A markdown table with a blank line after it."""
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return [*lines, ""]
