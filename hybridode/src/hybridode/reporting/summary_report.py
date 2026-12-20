"""The summary report of one variant: everything the tuning and the evaluation computed, in one file.

A report is written once the setting is chosen and the final runs with fresh seeds are evaluated. It holds
the study which chose the setting (its record, the trials, the repetition of the best one over seeds, the
learning curve over the amount of data) and the numbers of the final runs as mean and spread over their
seeds: the measures on the test patients, the optimistic ones on the training and validation patients, the
information criteria, the solver and the cost. The `.md` file is for reading, the `.json` file has the same
numbers for the comparison of the variants.

The reports go to the folder `.reports` of the module, which git ignores, unless another folder is given.
Every report is two files in that folder, named by data, network, variant and time, such as
`absorption--mlp_32x2_nll--pointwise--20261218-184826.md`, so the folder stays flat and sorts by data.
This package imports `tuning/` and `evaluation/`, and nothing imports it.
"""

import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from hybridode.data.dataset import TRAIN, VALID
from hybridode.data.io import runs_dir
from hybridode.evaluation.figures import plot_seed_spread
from hybridode.evaluation.report import DEFINITIONS, NOT_PRODUCED, ROWS, SOLVER_DEFINITIONS, STRUCTURE
from hybridode.evaluation.summary import summarize
from hybridode.reporting.summary_plots import plot_splits
from hybridode.tuning.learning_curve import plot_learning_curve
from hybridode.tuning.study import best_trial, failures, read_study

REPORTS = ".reports"
#: environment variable with another folder of the reports, which the tests use
REPORTS_ENV = "HYBRIDODE_REPORTS"


def reports_dir() -> Path:
    """The folder of the reports: `HYBRIDODE_REPORTS`, else `.reports` in the module.

    The folder is next to `pyproject.toml` when the package is used from its source tree, where git
    ignores it. An installed package has no such place and writes `reports` below `HYBRIDODE_RUNS`.
    """
    if REPORTS_ENV in os.environ:
        return Path(os.environ[REPORTS_ENV])
    root = Path(__file__).resolve().parents[3]
    if (root / "pyproject.toml").is_file() and (root / "src" / "hybridode").is_dir():
        return root / REPORTS
    return runs_dir() / "reports"


def write_report(final_runs: list[Path], study: Path | None = None, directory: Path | None = None) -> Path:
    """Writes the report of a variant as `<name>.md` and `<name>.json` and returns the path of the `.md`.

    The name is `<data>--<network>--<variant>--<time>`, the variant being the output form of the
    SimpleNN-Surrogate or the name of the other variants.

    Args:
        final_runs: The runs of the chosen setting with fresh seeds, which `evaluate` has evaluated.
        study: The study which chose the setting; without it the report has the evaluation only.
        directory: The folder of the files, by default `reports_dir()`; it is created.

    Raises:
        ValueError: The runs cannot be summarized (see `summarize`).
        FileExistsError: A report of that name exists, which is never overwritten.
    """
    summary = summarize(final_runs)
    first = json.loads((final_runs[0] / "run.json").read_text())
    evaluation = json.loads((final_runs[0] / "metrics.json").read_text())["evaluation"]
    created = datetime.now().astimezone()
    kind = first["output"] if first["variant"] == "simple_nn" else first["variant"]
    name = "--".join((first["data"], first["network"], kind, f"{created:%Y%m%d-%H%M%S}"))
    directory = reports_dir() if directory is None else directory
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / f"{name}{suffix}").exists() for suffix in (".md", ".json")):
        raise FileExistsError(f"the report {name} exists in {directory}")
    tuning = None if study is None else _tuning(study)
    overview = {
        "created": created.isoformat(timespec="seconds"),
        "data": first["data"],
        "network": first["network"],
        "variant": first["variant"],
        "output": first.get("output"),
        "commit": first["commit"],
        "uncommitted_changes": first["uncommitted_changes"],
        "device": first["device"],
        "runs": [_where(run) for run in final_runs],
        "study": None if study is None else _where(study),
    }
    figures = _figures(directory, name, final_runs, study, tuning, summary)
    document = overview | {
        "figures": {part: [file for file, _ in entries] for part, entries in figures.items()},
        "tuning": tuning,
        "summary": summary,
    }
    (directory / f"{name}.json").write_text(json.dumps(document, indent=2) + "\n")
    lines = (
        _head(overview, summary)
        + _tuning_lines(tuning, figures["tuning"])
        + _evaluation_lines(summary, evaluation, figures["evaluation"])
    )
    (directory / f"{name}.md").write_text("\n".join(lines) + "\n")
    return directory / f"{name}.md"


def combine_reports(reports: dict[str, Path]) -> Path:
    """Puts the reports of several variants of one case into one `.md`, with a table of them on top.

    The table has the normalized error against the truth on the test patients of every form, mean and
    spread over its final runs, and every report follows in full with its headings one level lower. The
    figures stay where they are and are linked from there, so the reports must lie in one folder, which
    is the folder of the combined report. Every form was tuned in a study of its own, so the table is
    an overview and not the final comparison, which needs the same budget for every model and the
    mechanistic baseline.

    Args:
        reports: The `.md` files which `write_report` returned, by the label of the form.

    Returns:
        The path of `<data>--<network>--all--<time>.md`.

    Raises:
        ValueError: No report, reports in different folders, or of different data or network.
        FileExistsError: A combined report of that name exists.
    """
    if not reports:
        raise ValueError("there is no report to combine")
    folders = {path.parent for path in reports.values()}
    if len(folders) != 1:
        raise ValueError(f"the reports lie in {len(folders)} folders, the figures are linked by name")
    directory = folders.pop()
    documents = {label: json.loads(path.with_suffix(".json").read_text()) for label, path in reports.items()}
    first = next(iter(documents.values()))
    if {(d["data"], d["network"]) for d in documents.values()} != {(first["data"], first["network"])}:
        raise ValueError("the reports differ in data or network")
    created = datetime.now().astimezone()
    name = "--".join((first["data"], first["network"], "all", f"{created:%Y%m%d-%H%M%S}"))
    path = directory / f"{name}.md"
    if path.exists():
        raise FileExistsError(f"the report {name} exists in {directory}")
    observables = list(first["summary"]["observables"])
    lines = [
        f"# All forms on {first['data']}, network {first['network']}",
        "",
        f"- created {created.isoformat(timespec='seconds')}; one report per form follows the table",
        "- every form was tuned in its own study, so this is an overview and not the final comparison, "
        "which needs the same budget for every model and the mechanistic baseline",
        "",
        "## Overview, normalized RMSE against the truth on the test patients",
        "",
        "| form | final runs | " + " | ".join(observables) + " | report |",
        "| --- | --- |" + " --- |" * (len(observables) + 1),
    ]
    for label, document in documents.items():
        errors = document["summary"]["observables"]
        cells = [_spread(errors[name].get("nrmse_truth"), ".3f") for name in observables]
        lines.append(
            f"| {label} | {document['summary']['runs']} | "
            + " | ".join(cells)
            + f" | `{reports[label].name}` |"
        )
    lines.append("")
    for label, report in reports.items():
        lines += [
            f"<!-- {label} -->",
            *("#" + line if line.startswith("#") else line for line in report.read_text().splitlines()),
            "",
        ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _figures(
    directory: Path, name: str, final_runs: list[Path], study: Path | None, tuning: dict | None, summary: dict
) -> dict[str, list[tuple[str, str]]]:
    """Writes the figures next to the report, named after it, and returns file and caption by section.

    The figures of the study and of the first final run are copied, the learning curve over the amount of
    data and the error on the parts of the split are drawn from the numbers of the report.
    """
    figures: dict[str, list[tuple[str, str]]] = {"tuning": [], "evaluation": []}

    def copy(source: Path, section: str, label: str, caption: str) -> None:
        if source.is_file():
            file = f"{name}--{label}.png"
            shutil.copyfile(source, directory / file)
            figures[section].append((file, caption))

    if study is not None:
        copy(study / "learning-curves.png", "tuning", "learning-curves", "Learning curve of every trial")
        for path in sorted(study.glob("axis-*.png")):
            copy(path, "tuning", path.stem, f"The selection loss of the trials over {path.stem[5:]}")
        if tuning and tuning["learning_curve"]:
            file = f"{name}--learning-curve-data.png"
            plot_learning_curve(directory / file, tuning["learning_curve"], "loss over the amount of data")
            figures["tuning"].append((file, "Loss over the number of training patients"))
    file = f"{name}--splits.png"
    plot_splits(directory / file, summary, "error on the parts of the split")
    figures["evaluation"].append(
        (file, "Normalized error on the parts of the split, mean and spread over seeds")
    )
    seed = summary["seeds"][0]
    for label, caption in (
        ("goodness_of_fit", f"Prediction against measurement at the measured points (seed {seed})"),
        ("bland_altman", f"Ratio of prediction and measurement, Bland-Altman (seed {seed})"),
        ("residual_boxplot", f"Squared weighted residuals per mapping (seed {seed})"),
        ("curves", f"Test curves at the measured points (seed {seed})"),
        ("test_fits", f"Test patients, curve between the sampling times (seed {seed})"),
        ("curve_parity", f"Curve against the truth on all sampling times (seed {seed})"),
        ("error_over_time", f"Error at each sampling time against the noise (seed {seed})"),
        ("error_by_input", f"Error of each patient over each input (seed {seed})"),
        ("calibration", f"Share of the measurements inside the interval of the error model (seed {seed})"),
        ("pkpd_parity", f"AUC, Cmax and tmax of the prediction against the simulated curve (seed {seed})"),
        ("extremes", f"Best, median and worst test patient (seed {seed})"),
        ("scans", f"Scans of the inputs, model and network (seed {seed})"),
        ("solver_steps", f"Solver steps of the test patients (seed {seed})"),
        ("latent_inputs", f"The initial latent state and the inputs (seed {seed})"),
        (
            "field_check",
            f"Diagnostic: learned field against the simulated derivative, simulated data only (seed {seed})",
        ),
    ):
        copy(final_runs[0] / f"{label}.png", "evaluation", label.replace("_", "-"), caption)
    file = f"{name}--seed-spread.png"
    plot_seed_spread(directory / file, final_runs, "error on the test patients over the seeds")
    figures["evaluation"].append((file, "The error on the test patients of every final run"))
    return figures


def _images(entries: list[tuple[str, str]]) -> list[str]:
    """Markdown for figures which lie next to the report."""
    lines: list[str] = []
    for file, caption in entries:
        lines += [f"![{caption}]({file})", "", f"*{caption}*", ""]
    return lines


def _where(path: Path) -> str:
    """A path relative to the runs folder where it lies in it, so that the report names no machine."""
    try:
        return str(path.resolve().relative_to(runs_dir().resolve()))
    except ValueError:
        return str(path)


def _tuning(directory: Path) -> dict:
    """What a study holds: trials and record, and the repetition and learning curve of its best trial."""
    study = read_study(directory)
    best = best_trial(study)
    extras: dict = {"repeat": None, "learning_curve": None}
    if best is not None:
        for key, name in (("repeat", "repeat"), ("learning_curve", "learning-curve")):
            path = directory / f"{name}-{best['trial']:03d}.json"
            extras[key] = json.loads(path.read_text()) if path.is_file() else None
    record = directory / "record.md"
    return {
        "directory": _where(directory),
        "name": study["name"],
        "goal": study["goal"],
        "budget": study["budget"],
        "trials": study["trials"],
        "best_trial": None if best is None else best["trial"],
        "failures": failures(study),
        "record": record.read_text() if record.is_file() else None,
    } | extras


def _number(value: float | None, spec: str) -> str:
    return "" if value is None or value != value else format(value, ".0f" if spec == "d" else spec)


def _spread(entry: dict | None, spec: str) -> str:
    """`mean +- std` of a spread of `summarize`, empty where the measure does not apply."""
    if entry is None or _number(entry["mean"], spec) == "":
        return ""
    return f"{_number(entry['mean'], spec)} +- {_number(entry['std'], spec.lstrip('+'))}"


def _head(overview: dict, summary: dict) -> list[str]:
    variant = overview["variant"] + (f" ({overview['output']})" if overview["output"] else "")
    return [
        f"# Summary of {variant} on {overview['data']}, network {overview['network']}",
        "",
        f"- created {overview['created']}, commit `{overview['commit'][:7]}`"
        + (", with uncommitted changes" if overview["uncommitted_changes"] else ""),
        f"- final runs: {summary['runs']} with the seeds {summary['seeds']} on the device "
        f"`{overview['device']}`; {summary['n_subjects']} test patients",
        f"- the study which chose the setting: `{overview['study'] or 'none given'}`",
        f"- a cell `a +- b` is the mean and the standard deviation of the sample over {summary['runs']} runs",
        "- the training and validation patients chose the setting, so their numbers are optimistic; only the "
        "test patients took part in no decision",
        "",
    ]


def _show(value: object) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _tuning_lines(tuning: dict | None, figures: list[tuple[str, str]]) -> list[str]:
    if tuning is None:
        return []
    budget = tuning["budget"]
    limit = "no time limit" if budget["time_limit"] is None else f"{budget['time_limit']:g} s per trial"
    lines = [
        "## Tuning",
        "",
        f"Study `{tuning['name']}` (`{tuning['directory']}`): {tuning['goal']}. Budget: {budget['trials']} "
        f"trials, {limit}, sampler seed {budget['sampler_seed']}. Failed trials: "
        + ", ".join(f"{name} {count}" for name, count in tuning["failures"].items())
        + ".",
        "",
    ]
    if tuning["record"]:
        lines += ["### Record of the study", "", *_demoted(tuning["record"]), ""]
    keys = list(tuning["trials"][0]["values"]) if tuning["trials"] else []
    lines += [
        "### Trials, by the selection loss on the validation patients (one seed, optimistic)",
        "",
        "| trial | " + " | ".join(f"`{key}`" for key in keys) + " | status | selection loss | seconds |",
        "| --- |" + " --- |" * (len(keys) + 3),
    ]
    for trial in tuning["trials"]:
        mark = " (best)" if trial["trial"] == tuning["best_trial"] else ""
        loss = "" if trial.get("select_loss") is None else f"{trial['select_loss']:.4g}"
        status = trial["status"] if not trial["failure"] else f"failed: {trial['failure']}"
        lines.append(
            f"| {trial['trial']}{mark} | "
            + " | ".join(_show(trial["values"][key]) for key in keys)
            + f" | {status} | {loss} | {trial.get('seconds', '')} |"
        )
    lines.append("")
    if tuning["repeat"]:
        loss = tuning["repeat"]["select_loss"]
        lines += [
            "### The best trial over seeds",
            "",
            f"{loss['n']} runs of trial {tuning['best_trial']} with the seeds {tuning['repeat']['seeds']}: "
            f"selection loss {_number(loss['mean'], '.4g')} +- {_number(loss['std'], '.4g')}, from "
            f"{_number(loss['min'], '.4g')} to {_number(loss['max'], '.4g')}; the study had "
            f"{_number(tuning['repeat']['study_value'], '.4g')} with its one seed.",
            "",
        ]
    if tuning["learning_curve"]:
        seeds = tuning["learning_curve"]["seeds"]
        lines += [
            f"### Learning curve over the amount of data, trial {tuning['learning_curve']['trial']}",
            "",
            f"Runs on a share of the training patients with the seeds {seeds}; the validation patients are "
            "the same for every share. The loss is the one the network was trained with. A training loss "
            "far below the validation loss which does not close with more data says that data would help; "
            "both high and close says that the model lacks capacity.",
            "",
            "| share | training patients | training loss | validation loss | failed runs |",
            "| --- | --- | --- | --- | --- |",
        ]
        for point in tuning["learning_curve"]["points"]:
            lines.append(
                f"| {point['share']:g} | {point['n_train']} | {_spread(point['train_loss'], '.4g')} | "
                f"{_spread(point['valid_loss'], '.4g')} | {point['failed']} |"
            )
        lines.append("")
    if figures:
        lines += ["### Figures of the study", "", *_images(figures)]
    return lines


def _demoted(text: str) -> list[str]:
    """The lines of a markdown text with its headings two levels lower, so they sit below ours."""
    return [f"##{line}" if line.startswith("#") else line for line in text.splitlines()]


def _evaluation_lines(summary: dict, evaluation: dict, figures: list[tuple[str, str]]) -> list[str]:
    parts = ((TRAIN, "train (optimistic)"), (VALID, "valid (optimistic)"), ("test", "test"))
    numbers = summary["evaluation"]
    lines = ["## Evaluation, mean over the final runs", ""]
    for name, measures in summary["observables"].items():
        lines += [f"### {name}", "", "| layer | measure | " + " | ".join(head for _, head in parts) + " |"]
        lines.append("| --- | --- |" + " --- |" * len(parts))
        for layer, label, path, spec in ROWS:
            key = ".".join(path)
            cells = [
                _spread(
                    measures.get(key) if part == "test" else numbers.get(f"{part}.observables.{name}.{key}"),
                    spec,
                )
                for part, _ in parts
            ]
            if any(cells):
                lines.append(f"| {layer} | {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "### Information criteria, training patients",
        "",
        "| parameters k | data points n_fit | patients | log-likelihood | AIC_nll | BIC_nll "
        "| AIC_fit | BIC_fit | AIC_sd | BIC_sd |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        "| "
        + " | ".join(
            _spread(numbers.get(f"information.{key}"), spec)
            for key, spec in (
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
        )
        + " |",
        "",
        "### Figures",
        "",
        *_images(figures),
    ]
    solver = evaluation.get("solver")
    if solver:
        lines += ["### Solver, on the test patients", "", "| measure | value |", "| --- | --- |"]
        lines += _solver_rows(numbers, solver["solver_swap"]["solver"], list(summary["observables"]))
        lines.append("")
    lines += ["### Cost, on the test patients", "", "| measure | value |", "| --- | --- |"]
    lines += _cost_rows(numbers)
    lines += [
        "",
        "## Definitions",
        "",
        *[f"- {text}" for text in DEFINITIONS],
        *([f"- {text}" for text in SOLVER_DEFINITIONS] if solver else []),
        "",
        "## Structure of the prediction, and what is left out",
        "",
        *[f"- {text}" for text in STRUCTURE],
        "",
        "## What this report does not hold",
        "",
        *[f"- {text}" for text in NOT_PRODUCED],
        "",
        "The report of a single run, `report.md` in the folder of that run, has the numbers of that seed.",
        "",
    ]
    return lines


def _solver_rows(numbers: dict, swapped: str, names: list[str]) -> list[str]:
    rows = [
        (
            "evaluations of the right-hand side per patient, forward (mean over the patients)",
            "evaluations.forward.mean",
            ".0f",
        ),
        (
            "evaluations on top of them for the gradient, backward (mean over the patients)",
            "evaluations.backward.mean",
            ".0f",
        ),
        (
            "largest change of the prediction at ten times stricter tolerances, in units of the scale",
            "numerical_error.max_difference",
            ".3g",
        ),
    ]
    for name in names:
        rows += [
            (
                f"normalized RMSE of {name} with the trained solver",
                f"solver_swap.nrmse_truth.{name}.trained",
                ".4g",
            ),
            (f"normalized RMSE of {name} with {swapped}", f"solver_swap.nrmse_truth.{name}.swapped", ".4g"),
            (f"difference of {name}", f"solver_swap.nrmse_truth.{name}.delta", "+.2g"),
        ]
    return [f"| {label} | {_spread(numbers.get('solver.' + key), spec)} |" for label, key, spec in rows]


def _cost_rows(numbers: dict) -> list[str]:
    predict = numbers["runtime.predict_seconds_per_patient"]
    gradient = numbers["runtime.gradient_seconds_per_batch"]
    rows = [
        f"| time of a prediction per patient, after the compilation | {_milliseconds(predict)} |",
        f"| time of the gradient of one batch, after the compilation | {_milliseconds(gradient)} |",
    ]
    memory = numbers.get("runtime.peak_memory_bytes")
    rows.append(
        "| peak memory | "
        + ("not reported by this device" if memory is None else _spread(memory, ".3g") + " bytes")
        + " |"
    )
    return rows


def _milliseconds(entry: dict) -> str:
    scaled = {key: 1000 * value for key, value in entry.items()}
    return _spread(scaled, ".3g") + " ms"
