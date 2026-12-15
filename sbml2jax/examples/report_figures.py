"""Figures of the SBML test suite for a status report.

Compares two runs of the suite (results files written by `sbml2jax-testsuite
run`) and draws a case with events, sbml2jax against the expected results.
Run it from `sbml2jax/`:

    git show <ref>:sbml2jax/testsuite/results.json > before.json
    uv run python examples/report_figures.py before.json testsuite/results.json <figures>

with `<figures>` the figure directory of a report, `../local/reports/<date>/figures`.
The reports are local and never committed.
"""

import logging
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sbml2jax.convert import convert_sbml2jax, load_module
from sbml2jax.testsuite.cases import ensure_suite, load_case
from sbml2jax.testsuite.compare import requested_frame
from sbml2jax.testsuite.report import reason
from sbml2jax.testsuite.results import CATEGORIES, load
from sbml2jax.testsuite.runner import run_jax, run_roadrunner

COLORS = {"pass": "#3d9b5f", "fail": "#d64545", "unsupported": "#eb6834", "skip": "#c9c8c1"}
BEFORE, AFTER = "#b5b4ad", "#2a78d6"
#: a case with a delayed event, drawn with its expected results
EVENT_CASE = "00071"


def _runs(counts: list[Counter]) -> list[tuple[float, Counter, str, str]]:
    """The offset, the counts, the color and the label of the bars of each run."""
    return [(-0.2, counts[0], BEFORE, "before"), (0.2, counts[1], AFTER, "after")]


def categories(before: list, after: list, path: Path) -> None:
    """The cases per category, before and after."""
    counts = [Counter(r.category for r in run) for run in (before, after)]
    x = np.arange(len(CATEGORIES))
    figure, axis = plt.subplots(figsize=(6.5, 3.2), layout="constrained")
    for offset, count, color, label in _runs(counts):
        values = [count[c] for c in CATEGORIES]
        bars = axis.bar(x + offset, values, 0.4, color=color, label=label)
        axis.bar_label(bars, fontsize=8)
    axis.set_xticks(x, CATEGORIES)
    axis.set_ylabel("cases")
    axis.set_title(f"SBML test suite 3.5.0, {len(after)} cases", fontsize=10, loc="left")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=150)


def unsupported(before: list, after: list, path: Path) -> None:
    """The reasons of the unsupported cases, before and after."""

    def short(message: str) -> str:
        return reason(message).removeprefix("UnsupportedError: unsupported: ")

    counts = [
        Counter(short(r.stages["sbml2jax"].message) for r in run if r.category == "unsupported")
        for run in (before, after)
    ]
    reasons = sorted(set(counts[0]) | set(counts[1]), key=lambda k: -(counts[0][k] + counts[1][k]))
    y = np.arange(len(reasons))
    figure, axis = plt.subplots(figsize=(7.5, 0.45 * len(reasons) + 1.2), layout="constrained")
    for offset, count, color, label in _runs(counts):
        bars = axis.barh(y + offset, [count[k] for k in reasons], 0.4, color=color, label=label)
        axis.bar_label(bars, fontsize=8, padding=2)
    axis.set_yticks(y, reasons, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("unsupported cases")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=150)


def event_case(path: Path) -> None:
    """A case with a delayed event: sbml2jax, roadrunner and the expected results."""
    case = load_case(ensure_suite() / EVENT_CASE)
    module = load_module(source=convert_sbml2jax(case.sbml_path), name=f"case_{EVENT_CASE}")
    quantities = {sid: (only, compartment) for sid, (compartment, only) in module.SPECIES.items()}
    jax_frame = requested_frame(run_jax(module, case), quantities, case.settings)
    roadrunner = run_roadrunner(case)
    variables = case.settings.variables
    figure, axes = plt.subplots(1, len(variables), figsize=(3.6 * len(variables), 3), layout="constrained")
    for axis, variable in zip(np.atleast_1d(axes), variables, strict=True):
        axis.plot(jax_frame["time"], jax_frame[variable], color=AFTER, label="sbml2jax")
        axis.plot(roadrunner["time"], roadrunner[variable], "--", color="#3d3d3a", lw=1, label="roadrunner")
        expected = case.expected
        axis.plot(expected["time"], expected[variable], "o", color="#eb6834", markersize=3, label="expected")
        axis.set(title=variable, xlabel="time")
        axis.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    figure.suptitle(f"case {EVENT_CASE}: an event with a delay", fontsize=10, x=0.01, ha="left")
    figure.savefig(path, dpi=150)


def main(before_path: Path, after_path: Path, directory: Path) -> None:
    """Write the figures into `directory`."""
    logging.disable(logging.WARNING)
    directory.mkdir(parents=True, exist_ok=True)
    before, after = load(before_path), load(after_path)
    categories(before, after, directory / "testsuite-categories.png")
    unsupported(before, after, directory / "testsuite-unsupported.png")
    event_case(directory / "testsuite-event-case.png")
    print(f"figures written to {directory}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python examples/report_figures.py BEFORE.json AFTER.json DIRECTORY")
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
