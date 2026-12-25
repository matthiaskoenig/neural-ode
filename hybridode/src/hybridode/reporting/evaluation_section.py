"""Section 4 of a report: the test patients over the final runs, in the three layers and the uncertainty.

Every number is the mean and the standard deviation over the final runs, and the value of every run is in
the table of per-seed values at the end of the section, so nothing is only a summary. The training and
validation patients are shown next to the test patients, marked as optimistic, because the setting was
chosen on them; no number of the tuning enters this section.
"""

from hybridode.data.dataset import TRAIN, VALID
from hybridode.evaluation.protocol import FIGURE_SECTIONS, Protocol
from hybridode.evaluation.report import NOT_PRODUCED, SOLVER_DEFINITIONS, STRUCTURE, definitions, rows
from hybridode.reporting.text import ReportFigure, images, number, spread, table

#: the heading of the table of the values of every run, which the comparison links to
SEED_HEADING = "Per-seed values"

#: label, path in the evaluation of a run, format: what the surrogate checks measure (layer 3)
SURROGATE_ROWS = (
    ("time of a prediction per patient, the surrogate (ms)", "surrogate.speed.seconds_per_patient", "ms"),
    (
        "time of a prediction per patient, the mechanistic model, same patients and device (ms)",
        "surrogate.speed.mechanistic_seconds_per_patient",
        "ms",
    ),
    ("speed-up of the surrogate (times)", "surrogate.speed.speedup", ".3g"),
    (
        "share of the patients whose mass balance is off by more than the tolerance",
        "surrogate.mass_balance.share",
        ".3f",
    ),
    (
        "largest deviation of the mass balance, relative to the dose",
        "surrogate.mass_balance.max_relative",
        ".3g",
    ),
    ("the same for the truth", "surrogate.mass_balance.truth_max_relative", ".3g"),
    ("share of the patients with a violation of the structure", "surrogate.violations.share", ".3f"),
)

#: label, path, format: the recovery of the generating parameters by the fit of A (layer 2)
RECOVERY_ROWS = (
    ("summed squared error of the logarithms, e_kappa", "recovery.e_kappa", ".3g"),
    ("recovery rate Q, the share of the starts with every parameter within the fold", "recovery.q", ".3f"),
    ("share of the Fisher intervals which contain the reference", "recovery.ci_coverage", ".3f"),
)

INFORMATION = (
    ("k", ".0f"),
    ("n_fit", ".0f"),
    ("n_subjects", ".0f"),
    ("log_likelihood", ".1f"),
    ("aic", ".1f"),
    ("bic", ".1f"),
    ("aic_fit", ".1f"),
    ("bic_fit", ".1f"),
    ("aic_sd", ".1f"),
    ("bic_sd", ".1f"),
)


def _value(entry: dict | None, spec: str) -> str:
    """A spread, where `ms` shows seconds as milliseconds."""
    if entry is not None and spec == "ms":
        entry = {key: 1000 * value for key, value in entry.items() if key != "values"}
        spec = ".3g"
    return spread(entry, spec)


def _rows(numbers: dict, definitions: tuple[tuple[str, str, str], ...]) -> list[str]:
    """The rows `| label | spread |` of the measures which exist."""
    found = [(label, _value(numbers.get(path), spec)) for label, path, spec in definitions]
    return [f"| {label} | {cell} |" for label, cell in found if cell]


def _observable_tables(summary: dict, protocol: Protocol) -> list[str]:
    """One table per observable: every measure of the three layers on the three parts of the split."""
    parts = ((TRAIN, "train (optimistic)"), (VALID, "valid (optimistic)"), ("test", "test"))
    numbers = summary["evaluation"]
    lines: list[str] = []
    for name, measures in summary["observables"].items():
        lines += [
            f"#### {name}",
            "",
            "| layer | measure | reference / domain | " + " | ".join(head for _, head in parts) + " |",
        ]
        lines.append("| --- | --- | --- |" + " --- |" * len(parts))
        for metric in rows(protocol, summary.get("noise_free", False)):
            key = metric.flat
            cells = [
                spread(
                    measures.get(key) if part == "test" else numbers.get(f"{part}.observables.{name}.{key}"),
                    metric.format,
                )
                for part, _ in parts
            ]
            if any(cells):
                lines.append(
                    f"| {metric.layer} | {metric.label} | {metric.cell} | " + " | ".join(cells) + " |"
                )
        lines.append("")
    return lines


def _system_table(summary: dict, protocol: Protocol) -> list[str]:
    """The table of the measures of the system as a whole, on the test patients of the final runs."""
    parts = ((TRAIN, "train (optimistic)"), (VALID, "valid (optimistic)"), ("test", "test"))
    numbers, measures = summary["evaluation"], summary.get("system", {})
    body = []
    for metric in rows(protocol, summary.get("noise_free", False), scope="system"):
        cells = [
            spread(
                measures.get(metric.flat) if part == "test" else numbers.get(f"{part}.system.{metric.flat}"),
                metric.format,
            )
            for part, _ in parts
        ]
        if any(cells):
            body.append(f"| {metric.layer} | {metric.label} | {metric.cell} | " + " | ".join(cells) + " |")
    if not body:
        return []
    return [
        "### The system as a whole",
        "",
        "| layer | measure | reference / domain | " + " | ".join(head for _, head in parts) + " |",
        "| --- | --- | --- |" + " --- |" * len(parts),
        *body,
        "",
    ]


def _solver_table(numbers: dict, swapped: str, names: list[str]) -> list[str]:
    definitions: list[tuple[str, str, str]] = [
        (
            "evaluations of the right-hand side per patient, forward (mean over the patients)",
            "solver.evaluations.forward.mean",
            ".0f",
        ),
        (
            "evaluations on top of them for the gradient, backward (mean over the patients)",
            "solver.evaluations.backward.mean",
            ".0f",
        ),
        (
            "largest change of the prediction at ten times stricter tolerances, in units of the scale",
            "solver.numerical_error.max_difference",
            ".3g",
        ),
        (
            "numerical error e_num, root mean square of the change over all times (mean over the patients)",
            "solver.numerical_error.e_num",
            ".3g",
        ),
    ]
    for name in names:
        definitions += [
            (
                f"normalized RMSE of {name} with the trained solver",
                f"solver.solver_swap.nrmse_truth.{name}.trained",
                ".4g",
            ),
            (
                f"normalized RMSE of {name} with {swapped}",
                f"solver.solver_swap.nrmse_truth.{name}.swapped",
                ".4g",
            ),
            (f"difference of {name}", f"solver.solver_swap.nrmse_truth.{name}.delta", "+.2g"),
        ]
    return _rows(numbers, tuple(definitions))


def _cost_table(numbers: dict) -> list[str]:
    memory = numbers.get("runtime.peak_memory_bytes")
    cells = _rows(
        numbers,
        (
            (
                "time of a prediction per patient, after the compilation (ms)",
                "runtime.predict_seconds_per_patient",
                "ms",
            ),
            (
                "time of the gradient of one batch, after the compilation (ms)",
                "runtime.gradient_seconds_per_batch",
                "ms",
            ),
        ),
    )
    return [
        *cells,
        "| peak memory | "
        + ("not reported by this device" if memory is None else spread(memory, ".3g") + " bytes")
        + " |",
    ]


def _uncertainty_tables(numbers: dict, protocol: Protocol, names: list[str]) -> list[str]:
    """One table per source of uncertainty: NLL, CRPS and the coverage with the mean width per level."""
    sources = sorted({path.split(".")[1] for path in numbers if path.startswith("uncertainty.")})
    levels = [f"{level:g}" for level in protocol.uncertainty.nominal_levels]
    lines: list[str] = []
    for source in sources:
        lines += [
            f"Source of the uncertainty: **{source}**",
            "",
            "| observable | NLL | CRPS | "
            + " | ".join(f"coverage {level}, mean width" for level in levels)
            + " |",
            "| --- | --- | --- |" + " --- |" * len(levels),
        ]
        for name in (*names, "all"):
            base = f"uncertainty.{source}." + ("pooled" if name == "all" else f"observables.{name}")
            cells = [
                f"{spread(numbers.get(f'{base}.coverage.{level}'), '.3f')}, "
                f"{spread(numbers.get(f'{base}.width.{level}'), '.3g')}"
                for level in levels
            ]
            lines.append(
                f"| {name} | {spread(numbers.get(f'{base}.nll'), '.4g')} | "
                f"{spread(numbers.get(f'{base}.crps'), '.4g')} | " + " | ".join(cells) + " |"
            )
        lines.append("")
    return lines


def _seed_tables(summary: dict, protocol: Protocol) -> list[str]:
    """The value of every final run, for every measure of the tables of the test patients."""
    seeds = [str(seed) for seed in summary["seeds"]]
    lines = [
        f"### {SEED_HEADING}",
        "",
        "Every number of the tables above for the test patients, one column for every final run; the "
        "columns are the seeds of the runs. The spread of the tables is over these values and holds the "
        "training seed only: the data and their split are the same in every run.",
        "",
    ]
    for name, measures in summary["observables"].items():
        body = []
        for metric in rows(protocol, summary.get("noise_free", False)):
            entry = measures.get(metric.flat)
            cells = [number(value, metric.format) for value in entry["values"]] if entry else []
            if any(cells):
                body.append([str(metric.layer), metric.label, *cells])
        lines += [f"#### {name}", "", *table(["layer", "measure", *seeds], body)]
    system = []
    for metric in rows(protocol, summary.get("noise_free", False), scope="system"):
        entry = summary.get("system", {}).get(metric.flat)
        cells = [number(value, metric.format) for value in entry["values"]] if entry else []
        if any(cells):
            system.append([str(metric.layer), metric.label, *cells])
    if system:
        lines += ["#### The system as a whole", "", *table(["layer", "measure", *seeds], system)]
    body = [
        [path, *[number(value, ".5g") for value in entry["values"]]]
        for path, entry in summary["evaluation"].items()
        if not path.startswith((f"{TRAIN}.", f"{VALID}."))
        and len(entry["values"]) == len(seeds)
        and any(value == value for value in entry["values"])
    ]
    return [
        *lines,
        "#### Information criteria, solver, cost, surrogate checks, recovery, uncertainty",
        "",
        *table(["quantity", *seeds], body),
    ]


def _figure_lines(figures: list[ReportFigure]) -> list[str]:
    """The figures below a heading of their family; a family without a figure has no heading."""
    lines = ["### Figures", ""]
    for section, heading in FIGURE_SECTIONS.items():
        shown = [figure for figure in figures if figure.section == section]
        if shown:
            lines += [f"#### {heading}", "", *images(shown)]
    return lines


def evaluation_lines(
    summary: dict,
    protocol: Protocol,
    solver: dict | None,
    figures: list[ReportFigure],
) -> list[str]:
    """The section 4 of a report.

    Args:
        summary: The summary of the final runs (`evaluation.summary.summarize`).
        protocol: The evaluation protocol the runs were evaluated with.
        solver: The solver checks of the first run (for the name of the second solver), or `None`.
        figures: The figures of the section, each with its family.
    """
    numbers, names = summary["evaluation"], list(summary["observables"])
    fixed = "information.model_parameters" in numbers and "information.k" not in numbers
    cycles = any("period_valid" in entries for entries in summary["observables"].values())
    runs = summary["runs"]
    lines = [
        "## 4. Test-set evaluation and diagnostics",
        "",
        f"Mean and standard deviation of the sample over {runs} final run{'s' if runs > 1 else ''} with the "
        f"seeds {summary['seeds']}, {summary['n_subjects']} test patients; a single run has no spread. The "
        "values of every run are in the table of per-seed values below. Layer 1 covers pharmacometrics, "
        "layer 2 predictive accuracy and uncertainty "
        "(including the extrapolation), layer 3 model and system diagnostics.",
        "",
        "### Layers 1 and 2, and the checks of the structure, per observable",
        "",
        *_observable_tables(summary, protocol),
        *_system_table(summary, protocol),
    ]
    if "information.k" in numbers:
        lines += [
            "### Information criteria, training patients",
            "",
            "| parameters k | data points n_fit | patients | log-likelihood | AIC_nll | BIC_nll "
            "| AIC_fit | BIC_fit | AIC_sd | BIC_sd |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            "| "
            + " | ".join(spread(numbers.get(f"information.{key}"), spec) for key, spec in INFORMATION)
            + " |",
            "",
        ]
    if solver:
        lines += [
            "### Layer 3: solver, on the test patients",
            "",
            "| measure | value |",
            "| --- | --- |",
            *_solver_table(numbers, solver["solver_swap"]["solver"], names),
            "",
        ]
    surrogate = _rows(numbers, SURROGATE_ROWS)
    if surrogate:
        lines += [
            "### Layer 3: surrogate checks against the mechanistic model, on the test patients",
            "",
            "| measure | value |",
            "| --- | --- |",
            *surrogate,
            "",
        ]
    recovery = _rows(numbers, RECOVERY_ROWS)
    if recovery:
        lines += [
            "### Layer 3: recovery of the generating parameters",
            "",
            "| measure | value |",
            "| --- | --- |",
            *recovery,
            "",
        ]
    uncertainty = _uncertainty_tables(numbers, protocol, names)
    if uncertainty:
        lines += ["### Uncertainty: NLL, CRPS and calibration of the intervals", "", *uncertainty]
    lines += [
        "### Cost, on the test patients",
        "",
        "| measure | value |",
        "| --- | --- |",
        *_cost_table(numbers),
        "",
        *_figure_lines(figures),
        *_seed_tables(summary, protocol),
        "",
        "### Definitions",
        "",
        *[f"- {text}" for text in definitions(fixed, cycles)],
        *([f"- {text}" for text in SOLVER_DEFINITIONS] if solver else []),
        "",
        "### Structure of the prediction, and what is left out",
        "",
        *[f"- {text}" for text in (STRUCTURE[:1] if fixed else STRUCTURE)],
        "",
        "### What this report does not hold",
        "",
        *[f"- {text}" for text in NOT_PRODUCED],
        "",
        "The report of a single run, `report.md` in the folder of that run, has the numbers of that seed.",
        "",
    ]
    return lines
