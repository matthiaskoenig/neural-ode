"""The Single-Variant Report of one variant on one case: five sections, from model to synthesis.

The report has five parts: the model and its delta to the mechanistic
model A, the data and their provenance, the tuning, the evaluation of the final runs on the test patients,
and the synthesis with a verdict on every claim which applies. It is written once the setting is chosen and
the final runs with fresh seeds are evaluated, and for A once the model is fitted and evaluated. The `.md`
file is for reading, the `.json` file has the same numbers for the comparison of the variants
(`reporting.comparison`).

The reports go to the folder `.reports` of the module, which git ignores, unless another folder is given.
Every report is a folder of its own in it, named by time, variant and data (`<time>--<variant>--<data>`), with
`report.md`, `report.json`, `report.pdf` and the figures, so the folders sort by time.
This package imports `tuning/` and `evaluation/`, and nothing imports it.
"""

import dataclasses
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

from hybridode.data.config import DataConfig, read_data_config
from hybridode.data.io import runs_dir
from hybridode.evaluation.ensemble import evaluate_ensemble
from hybridode.evaluation.figures import plot_seed_spread
from hybridode.evaluation.protocol import Protocol, default_protocol
from hybridode.evaluation.summary import summarize, with_ensemble
from hybridode.reporting.claims import Claim, assess
from hybridode.reporting.evaluation_section import evaluation_lines
from hybridode.reporting.pdf import write_pdf
from hybridode.reporting.summary_plots import plot_splits
from hybridode.reporting.text import ReportFigure, demoted, images, number, show, spread, table, where
from hybridode.setup.blocks.ode import current_solver
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.setup.variants import MECHANISTIC, REGISTRY
from hybridode.tuning.learning_curve import plot_learning_curve
from hybridode.tuning.space import applies_to
from hybridode.tuning.study import best_trial, failures, read_study

#: the stem of a further page of a figure: `<name>-02`
PAGE = re.compile(r"-\d{2}$")

REPORTS = ".reports"
#: environment variable with another folder of the reports, which the tests use
REPORTS_ENV = "HYBRIDODE_REPORTS"

#: what each variant is, its structural change against the mechanistic model A, and what its structure
#: guarantees by construction; everything else is learned and is checked in the evaluation. Each variant
#: declares it in `setup/variants/`.
FACTS: dict[str, tuple[str, str, str]] = {name: spec.facts for name, spec in REGISTRY.items()}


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


def report_folder(directory: Path, created: datetime, kind: str, data: str) -> Path:
    """Creates the folder `<time>--<kind>--<data>` of a new report; `kind` is a variant or `comparison`.

    Raises:
        FileExistsError: A report of that name exists, which is never overwritten.
    """
    folder = directory / f"{created:%Y%m%d-%H%M%S}--{kind}--{data}"
    folder.mkdir(parents=True)
    return folder


def write_report(
    final_runs: list[Path],
    studies: list[Path] | None = None,
    directory: Path | None = None,
    demonstration: str | None = None,
    pdf: bool = True,
) -> Path:
    """Writes the Single-Variant Report into a folder of its own and returns the path of its `report.md`.

    The folder is `<time>--<variant>--<data>` and holds `report.md`, `report.json` with the same numbers,
    `report.pdf` and the figures.

    Args:
        final_runs: The runs of the chosen setting with fresh seeds, which `evaluate` has evaluated; for
            variant A the fit, which has no seed to vary.
        studies: The studies which chose the setting, in the order they were run, with their verdicts in
            `record.md`; without them the setting is marked as not tuned.
        directory: Where the folder of the report is created, by default `reports_dir()`.
        demonstration: Why the run is a demonstration (reduced subjects, trials or steps), `None` for a
            run which may enter a comparison. A run with fewer seeds than the protocol is one anyway.
        pdf: Whether `report.pdf` is written, which needs a local browser (`reporting.pdf`).

    Raises:
        ValueError: The runs cannot be summarized (see `summarize`).
        FileExistsError: A report of that name exists, which is never overwritten.
    """
    protocol = default_protocol()
    summary = summarize(final_runs)
    first = json.loads((final_runs[0] / "run.json").read_text(encoding="utf-8"))
    evaluation = json.loads((final_runs[0] / "metrics.json").read_text(encoding="utf-8"))["evaluation"]
    data = read_data_config(final_runs[0] / "data.toml")
    variant = first["variant"]
    learning = None if variant == MECHANISTIC else read_learning_config(final_runs[0] / "network.toml")
    created = datetime.now().astimezone()
    folder = report_folder(reports_dir() if directory is None else directory, created, variant, first["data"])
    if REGISTRY[variant].trained and len(final_runs) > 1:
        # the final runs are the members of the deep ensemble, whose spread is the parameter uncertainty
        ensemble = folder / _file("interval_calibration_ensemble")
        scores = evaluate_ensemble(final_runs, protocol, ensemble)["uncertainty"]
        summary = with_ensemble(summary, scores)
    studies = studies or []
    tuning = [_study(study) for study in studies]
    status = _status(variant, summary, protocol, studies, demonstration)
    claims = assess(variant, summary, protocol, data.observed)
    figures = {
        "tuning": _tuning_figures(folder, studies, tuning),
        "evaluation": _evaluation_figures(folder, final_runs, summary, protocol),
    }
    overview = {
        "created": created.isoformat(timespec="seconds"),
        "data": first["data"],
        "network": first["network"],
        "variant": variant,
        "parameter_source": first.get("parameter_source", "trained" if variant != MECHANISTIC else "legacy"),
        "commit": first["commit"],
        "uncommitted_changes": first["uncommitted_changes"],
        "device": first["device"],
        "dataset_hash": data.data_hash(),
        "regime": data.regime,
        "observed": data.observed,
        "split_seed": data.split_seed,
        "runs": [where(run) for run in final_runs],
        "studies": [where(study) for study in studies],
        "status": status,
    }
    document = overview | {
        "figures": {part: [figure.file for figure in entries] for part, entries in figures.items()},
        "model": _model_facts(variant, learning, summary),
        "tuning": tuning,
        "tuning_spent": _spent(tuning, final_runs),
        "claims": [dataclasses.asdict(claim) for claim in claims],
        "summary": summary,
    }
    (folder / "report.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    lines = [
        *_head(overview, summary),
        *_model_lines(variant, learning, data, summary),
        *_data_lines(data, final_runs[0]),
        *_tuning_lines(variant, tuning, figures["tuning"], final_runs[0], studies, learning),
        *evaluation_lines(summary, protocol, evaluation.get("solver"), figures["evaluation"]),
        *_synthesis_lines(variant, claims, summary, status),
    ]
    report = folder / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if pdf:
        write_pdf(report)
    return report


def _status(
    variant: str, summary: dict, protocol: Protocol, studies: list[Path], demonstration: str | None
) -> dict:
    """What marks the report as a demonstration or as less tuned, so that a comparison can leave it out.

    A run with fewer seeds than the protocol and a run which says it is a demonstration are demonstrations
    (a rule of the protocol); a trained variant without a study has an untuned setting, which is labelled
    `less tuned` and not `inferior` (rule 3).
    """
    reasons = [] if demonstration is None else [demonstration]
    if variant != MECHANISTIC and summary["runs"] < protocol.seeds.count:
        reasons.append(f"{summary['runs']} final runs, the protocol has {protocol.seeds.count}")
    return {
        "demonstration": bool(reasons),
        "reasons": reasons,
        "less_tuned": variant != MECHANISTIC and not studies,
    }


def _head(overview: dict, summary: dict) -> list[str]:
    status = overview["status"]
    lines = [
        f"# Report of {overview['variant']} on {overview['data']}, network {overview['network'] or 'none'}",
        "",
        f"- created {overview['created']}, commit `{overview['commit'][:7]}`"
        + (", with uncommitted changes" if overview["uncommitted_changes"] else ""),
        f"- final runs: {summary['runs']} with the seeds {summary['seeds']} on the device "
        f"`{overview['device']}`; {summary['n_subjects']} test patients",
        *(
            ["- a single deterministic run: a cell is its value, without a spread"]
            if summary["runs"] == 1
            else [
                "- a cell `a +- b` is the mean and the standard deviation of the sample over the final runs; "
                "the value of each run is in the table of per-seed values of section 4"
            ]
        ),
        "- the training and validation patients chose the setting, so their numbers are optimistic; only the "
        "test patients took part in no decision, and no number of the tuning is in section 4",
    ]
    if status["demonstration"]:
        lines.append(
            "- **DEMONSTRATION, left out of every comparison between variants**: "
            + "; ".join(status["reasons"])
        )
    if status["less_tuned"]:
        lines.append(
            "- **less tuned**: no study chose this setting, so it is the starting setting; a difference to "
            "a tuned variant is a difference of the budget, not a verdict on the model"
        )
    return [*lines, ""]


def _model_facts(variant: str, learning: LearningConfig | None, summary: dict) -> dict:
    kind, delta, invariants = FACTS[variant]
    k = summary["evaluation"].get("information.model_parameters")
    return {
        "kind": kind,
        "delta": delta,
        "invariants": invariants,
        "parameters": None if k is None else k["mean"],
        "network": None if learning is None else dataclasses.asdict(learning.network),
        "training": None if learning is None else dataclasses.asdict(learning.training),
    }


def _model_lines(variant: str, learning: LearningConfig | None, data: DataConfig, summary: dict) -> list[str]:
    kind, delta, invariants = FACTS[variant]
    numerics = data.numerics
    numbers = summary["evaluation"]
    fixed = variant == MECHANISTIC and "information.k" not in numbers
    solver = "" if REGISTRY[variant].uses_solver else " (this variant has no solver)"
    rows = [
        ["generator solver", f"{data.generator_solver}, rtol {data.rtol:g}, atol {data.atol:g}"],
        ["A solver", numerics.mechanistic_solver],
        [
            "prediction solver",
            numerics.mechanistic_solver
            if variant == MECHANISTIC
            else (current_solver() if REGISTRY[variant].uses_solver else "none"),
        ],
        ["variant", f"`{variant}`: {kind}"],
        ["structural change against A", delta],
        [
            "known model parameters"
            if fixed
            else ("fitted parameters k" if variant == MECHANISTIC else "trainable parameters k"),
            spread(
                numbers.get("information.fixed_parameters" if fixed else "information.model_parameters"), "d"
            ),
        ],
        [
            "frozen numerics, `[numerics]` of the data file",
            f"rtol {numerics.rtol:g}, atol {numerics.atol:g}, at most {numerics.max_steps} solver steps of a "
            f"curve; the same for A and the models which solve an ODE{solver}",
        ],
        ["structural invariants", invariants],
    ]
    checks = [
        f"{label} {spread(numbers.get(path), spec)}"
        for label, path, spec in (
            ("share of the patients with a violation", "surrogate.violations.share", ".3f"),
            ("largest change at stricter tolerances", "solver.numerical_error.max_difference", ".3g"),
        )
        if numbers.get(path) is not None
    ]
    rows.append(["status of the invariants on the test patients", "; ".join(checks) or "not measured"])
    lines = ["## 1. Model specification and delta to variant A", "", *table(["item", "value"], rows)]
    if learning is not None:
        lines += ["Network and training of the final runs:", "", *_config_table(learning, variant)]
    return lines


def _config_table(learning: LearningConfig, variant: str) -> list[str]:
    """The network and training keys which this variant reads; the seed is the one of each final run."""
    network, training = dataclasses.asdict(learning.network), dataclasses.asdict(learning.training)

    def reads(group: str, key: str) -> bool:
        """The variant reads the key: every variant does, or this one declares it (`config_keys`)."""
        owners = applies_to(f"{group}.{key}")
        return key not in ("seed", "weights") and (owners is None or variant in owners)

    return table(
        ["table", "key", "value"],
        [
            *[["network", key, show(value)] for key, value in network.items() if reads("network", key)],
            *[["training", key, show(value)] for key, value in training.items() if reads("training", key)],
        ],
    )


def _data_lines(data: DataConfig, run: Path) -> list[str]:
    subjects = json.loads((run / "run.json").read_text(encoding="utf-8")).get("subjects", {})
    noise_free = data.regime == "noise_free"
    train = 1 - data.validation_fraction - data.test_fraction
    return [
        "## 2. Data regime and provenance",
        "",
        *table(
            ["item", "value"],
            [
                ["system", f"`{data.name}`"],
                ["data regime", f"`{data.regime}`, observed `{data.observed}`"],
                ["patients M", f"{data.n_subjects}, split by patient"],
                [
                    "split",
                    f"{train:.0%} train, {data.validation_fraction:.0%} valid, {data.test_fraction:.0%} "
                    f"test, split seed {data.split_seed}; patients "
                    + ", ".join(f"{part} {count}" for part, count in subjects.items()),
                ],
                [
                    "scaling",
                    "physical units"
                    if json.loads((run / "run.json").read_text(encoding="utf-8"))["variant"] == MECHANISTIC
                    else "training split",
                ],
                ["data seed", str(data.seed)],
                ["dataset hash", f"`{data.data_hash()}`"],
            ],
        ),
        "Observables and their noise:",
        "",
        *table(
            ["observable", "role", "measured", "additive noise", "proportional noise", "cumulative"],
            [
                [
                    name,
                    observable.role,
                    "yes" if name in data.measured_names else "no (not in the output vector)",
                    number(0.0 if noise_free else observable.additive, ".4g"),
                    number(0.0 if noise_free else observable.proportional, ".4g"),
                    "yes" if observable.cumulative else "no",
                ]
                for name, observable in data.observables.items()
            ],
        ),
    ]


def _study(directory: Path) -> dict:
    """What a study holds: trials and record with its verdict, and the repetition and learning curve."""
    study = read_study(directory)
    best = best_trial(study)
    extras: dict = {"repeat": None, "learning_curve": None}
    if best is not None:
        for key, name in (("repeat", "repeat"), ("learning_curve", "learning-curve")):
            path = directory / f"{name}-{best['trial']:03d}.json"
            extras[key] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    record = directory / "record.md"
    text = record.read_text(encoding="utf-8") if record.is_file() else None
    verdict = re.search(r"Verdict: \*\*(\w+)\*\*", text or "")
    return {
        "directory": where(directory),
        "name": study["name"],
        "goal": study["goal"],
        "started": study["started"],
        "budget": study["budget"],
        "trials": study["trials"],
        "best_trial": None if best is None else best["trial"],
        "failures": failures(study),
        "seconds": sum(trial.get("seconds", 0.0) for trial in study["trials"]),
        "verdict": verdict.group(1) if verdict else "open",
        "record": text,
    } | extras


def _spent(tuning: list[dict], final_runs: list[Path]) -> dict:
    """The budget spent on the setting: trials and seconds of the studies, training of the final runs."""
    records = [json.loads((run / "run.json").read_text(encoding="utf-8")) for run in final_runs]
    seconds = [record.get("training_seconds") or record.get("fit", {}).get("seconds") for record in records]
    return {
        "studies": len(tuning),
        "trials": sum(len(study["trials"]) for study in tuning),
        "seconds": sum(study["seconds"] for study in tuning),
        "final_training_seconds": [value for value in seconds if value is not None],
    }


def _flat(config: LearningConfig) -> dict[str, object]:
    return {
        f"{name}.{key}": value
        for name, values in (
            ("network", dataclasses.asdict(config.network)),
            ("training", dataclasses.asdict(config.training)),
        )
        for key, value in values.items()
    }


def _tuning_lines(
    variant: str,
    tuning: list[dict],
    figures: list[ReportFigure],
    run: Path,
    studies: list[Path],
    final: LearningConfig | None,
) -> list[str]:
    lines = ["## 3. Tuning summary and diagnostics", ""]
    if variant == MECHANISTIC:
        return [*lines, *_fit_lines(run)]
    if not tuning:
        return [
            *lines,
            "No study chose this setting: the final runs use the starting setting of the network file, "
            "so the model is *less tuned*, not inferior.",
            "",
        ]
    baseline = read_learning_config(studies[0] / "network.toml")
    trials, seconds = sum(len(s["trials"]) for s in tuning), sum(s["seconds"] for s in tuning)
    plural = "study" if len(tuning) == 1 else "studies"
    lines += [
        f"Baseline: the network file `{baseline.name}`, the setting the first study started from. "
        f"{len(tuning)} {plural} ran in the order below; spent budget {trials} trials, "
        f"{seconds / 60:.1f} minutes of training in the trials. A study with the verdict `reject` or `open` "
        "did not change the setting.",
        "",
        *table(
            ["#", "study", "goal", "verdict", "trials", "failed (nan, step_limit, timeout)", "minutes"],
            [
                [
                    str(k),
                    f"`{study['name']}`",
                    study["goal"],
                    study["verdict"],
                    str(len(study["trials"])),
                    ", ".join(str(count) for count in study["failures"].values()),
                    f"{study['seconds'] / 60:.1f}",
                ]
                for k, study in enumerate(tuning, start=1)
            ],
        ),
    ]
    if final is not None:
        was, now = _flat(baseline), _flat(final)
        changed = [[key, show(was.get(key)), show(now[key])] for key in now if now[key] != was.get(key)]
        lines += [
            "Frozen winning configuration, the keys of the final runs which differ from the baseline:",
            "",
            *(
                table(["key", "baseline", "frozen"], changed)
                if changed
                else ["The baseline is the setting.", ""]
            ),
        ]
    for k, study in enumerate(tuning, start=1):
        lines += [f"### Launch record {k}: `{study['name']}` ({study['verdict']})", ""]
        lines += [*demoted(study["record"], 3), ""] if study["record"] else ["No record was written.", ""]
    lines += _last_study_lines(tuning[-1])
    if figures:
        lines += ["### Figures of the studies", "", *images(figures)]
    return lines


def _fit_lines(run: Path) -> list[str]:
    """The fit of variant A in place of the tuning: the multistart, the estimates, the model validation."""
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if not record.get("fit", {}).get("estimates"):
        return ["Mechanistic reference with known parameters. No training or calibration was performed.", ""]
    fit = record["fit"]
    validation = json.loads((run / "validation.json").read_text(encoding="utf-8"))
    accepted = "accepted" if fit["accepted"] else "not accepted"
    return [
        f"The model is fitted, not trained: strategy `{fit['strategy']}`, {fit['starts']} starting points "
        f"of the multistart, {fit['iterations']} iterations of each, {fit['seconds']} s; the fit is "
        f"{accepted} by the model validation. The multistart has the best of its starts, the model "
        "validation compares the error on the training and on the validation curves and accepts a fit "
        "whose ratio is at most the limit.",
        "",
        *table(
            [
                "strategy",
                "RMSE_w training",
                "RMSE_w validation",
                "validation points",
                "ratio",
                "limit",
                "accepted",
            ],
            [
                [
                    d["strategy"],
                    number(d["training"], ".4g"),
                    number(d["validation"], ".4g"),
                    str(d["n_validation"]),
                    number(d["ratio"], ".3g"),
                    number(d["max_ratio"], ".3g"),
                    "yes" if d["accepted"] else "no",
                ]
                for d in validation["decisions"]
            ],
        ),
        "Estimates:",
        "",
        *table(
            ["parameter", "estimate"], [[name, f"{value:.4g}"] for name, value in fit["estimates"].items()]
        ),
    ]


def _last_study_lines(study: dict) -> list[str]:
    """The trials of the last study, the repetition of its best trial and its learning curve."""
    keys = list(study["trials"][0]["values"]) if study["trials"] else []
    lines = [
        f"### Trials of `{study['name']}`, by the selection loss on the validation patients "
        "(one seed, optimistic)",
        "",
        *table(
            ["trial", *[f"`{key}`" for key in keys], "status", "selection loss", "seconds"],
            [
                [
                    f"{trial['trial']}" + (" (best)" if trial["trial"] == study["best_trial"] else ""),
                    *[show(trial["values"][key]) for key in keys],
                    trial["status"] if not trial["failure"] else f"failed: {trial['failure']}",
                    number(trial.get("select_loss"), ".4g"),
                    str(trial.get("seconds", "")),
                ]
                for trial in study["trials"]
            ],
        ),
    ]
    if study["repeat"]:
        loss = study["repeat"]["select_loss"]
        lines += [
            "### The best trial over seeds (the equivalence band)",
            "",
            f"{loss['n']} runs of trial {study['best_trial']} with the seeds {study['repeat']['seeds']}: "
            f"selection loss {number(loss['mean'], '.4g')} +- {number(loss['std'], '.4g')}, from "
            f"{number(loss['min'], '.4g')} to {number(loss['max'], '.4g')}; the study had "
            f"{number(study['repeat']['study_value'], '.4g')} with its one seed. Settings whose lower "
            "envelope lies inside this band are not distinguishable.",
            "",
        ]
    if study["learning_curve"]:
        curve = study["learning_curve"]
        lines += [
            f"### Learning curve over the amount of data, trial {curve['trial']}",
            "",
            f"Runs on a share of the training patients with the seeds {curve['seeds']}; the validation "
            "patients are the same for every share. A training loss far below the validation loss which does "
            "not close with more data says that data would help; both high and close says that the model "
            "lacks capacity.",
            "",
            *table(
                ["share", "training patients", "training loss", "validation loss", "failed runs"],
                [
                    [
                        f"{point['share']:g}",
                        str(point["n_train"]),
                        spread(point["train_loss"], ".4g"),
                        spread(point["valid_loss"], ".4g"),
                        str(point["failed"]),
                    ]
                    for point in curve["points"]
                ],
            ),
        ]
    return lines


def _file(label: str) -> str:
    """The file of a figure in the folder of a report."""
    return f"{label.replace('_', '-')}.png"


def _further(path: Path) -> list[Path]:
    """The further pages of a figure of many observables, `<name>-02.png` onwards (`page_path`)."""
    return sorted(path.parent.glob(f"{path.stem}-[0-9][0-9]{path.suffix}"))


def _page(figure: ReportFigure, file: str, page: int) -> ReportFigure:
    """A page of a figure; how to read it is told once, below its first page."""
    if page == 1:
        return dataclasses.replace(figure, file=file)
    return dataclasses.replace(figure, file=file, title=f"{figure.title}, page {page}", description="")


def _drawn(folder: Path, figure: ReportFigure) -> list[ReportFigure]:
    """A figure which was drawn into the folder of the report, with its further pages.

    A figure which was not drawn, because it needs more than this report has, gives an empty list.
    """
    path = folder / figure.file
    if not path.is_file():
        return []
    pages = [path, *_further(path)]
    return [_page(figure, file.name, page) for page, file in enumerate(pages, start=1)]


def _copy(source: Path, folder: Path, name: str, figure: ReportFigure) -> list[ReportFigure]:
    """Copies a figure of a run and its further pages next to the report.

    A figure which does not exist gives an empty list.
    """
    if not source.is_file():
        return []
    copied = []
    for page, path in enumerate([source, *_further(source)], start=1):
        file = f"{name}.png" if page == 1 else f"{name}-{page:02d}.png"
        shutil.copyfile(path, folder / file)
        copied.append(_page(figure, file, page))
    return copied


def _tuning_figures(folder: Path, studies: list[Path], tuning: list[dict]) -> list[ReportFigure]:
    """Copies the figures of the studies next to the report and draws the learning curve of the last one."""
    figures: list[ReportFigure] = []
    for k, (study, record) in enumerate(zip(studies, tuning, strict=True), start=1):
        for label, caption in (
            ("learning-curves", "learning curve of every trial"),
            ("grad-norm", "norm of the gradient of every trial before clipping"),
            ("noise-parameters", "learned error model of every trial against the noise of the data"),
        ):
            figure = ReportFigure("", f"{record['name']}: {caption}")
            figures += _copy(study / f"{label}.png", folder, f"study{k}--{label}", figure)
        for path in sorted(study.glob("axis-*.png")):
            if PAGE.search(path.stem):
                continue
            title = (
                f"{record['name']}: selection loss of the trials over {path.stem[5:]}, with the lower "
                "envelope and the equivalence band where there are"
            )
            figures += _copy(path, folder, f"study{k}--{path.stem}", ReportFigure("", title))
    if tuning and tuning[-1]["learning_curve"]:
        file = _file("learning_curve_data")
        plot_learning_curve(folder / file, tuning[-1]["learning_curve"], "loss over the amount of data")
        figures.append(ReportFigure(file, "Loss over the number of training patients"))
    return figures


def _evaluation_figures(
    folder: Path, final_runs: list[Path], summary: dict, protocol: Protocol
) -> list[ReportFigure]:
    """The figures of the evaluation protocol which exist, in its order, next to the report.

    Those of a run are copied from the first final run. The error on the parts of the split and the seed
    spread are drawn here from all of them, the calibration of the ensemble was drawn with its scores. A
    figure of many observables has further pages, drawn or copied, which are shown after its first.
    """
    plot_splits(folder / _file("splits"), summary, "error on the parts of the split")
    if len(final_runs) > 1:
        title = "error on the test patients over the seeds"
        plot_seed_spread(folder / _file("seed_spread"), final_runs, title)
    figures: list[ReportFigure] = []
    for spec in protocol.figures:
        title = spec.caption.format(seed=summary["seeds"][0], runs=len(final_runs))
        figure = ReportFigure(_file(spec.label), title, spec.description, spec.section)
        drawn = _drawn(folder, figure)
        if drawn:
            figures += drawn
        else:
            source = final_runs[0] / f"{spec.label}.png"
            figures += _copy(source, folder, Path(figure.file).stem, figure)
    return figures


def _synthesis_lines(variant: str, claims: list[Claim], summary: dict, status: dict) -> list[str]:
    """Section 5: the verdict on every claim which applies, and the answers to the research questions."""
    lines = [
        "## 5. Synthesis and interpretation",
        "",
        "The claims of the thesis which apply to this variant. The verdict is a rule on the "
        "mean over the final runs with the thresholds of `[claims]` in the evaluation protocol: `supported`, "
        "`not supported`, or `not assessable` where the measure does not exist for this case.",
        "",
        *table(
            ["claim", "question", "comparator", "evidence", "verdict"],
            [[c.claim, c.questions, c.comparator, c.evidence, f"**{c.verdict}**"] for c in claims],
        ),
        "Research questions, as far as this variant and this case answer them:",
        "",
    ]
    for question, text in _answers(variant, claims, summary):
        lines.append(f"- **{question}** {text}")
    lines += [
        "",
        "Limits of this report:",
        "",
        "- one data regime of one system; the spread is over training seeds only, the data and their split "
        "are fixed, so a verdict says nothing on other data",
    ]
    if status["demonstration"]:
        lines.append("- a demonstration: " + "; ".join(status["reasons"]) + ", so no comparison may use it")
    if status["less_tuned"]:
        lines.append("- less tuned: the setting was not chosen by a study of this report")
    return [*lines, ""]


def _answers(variant: str, claims: list[Claim], summary: dict) -> list[tuple[str, str]]:
    """What the claims say about the research questions, one sentence for each question."""
    by_question: dict[str, list[Claim]] = {}
    for claim in claims:
        by_question.setdefault(claim.questions, []).append(claim)
    answers = []
    for question, label in (
        ("RQ1", "Modelling paradigm and its trade-offs."),
        ("RQ2", "Speed against fidelity."),
        ("RQ3", "Partial observability."),
        ("RQ4", "Extrapolation."),
    ):
        found = by_question.get(question, [])
        if not found:
            answers.append((label, "no claim of this variant addresses it."))
            continue
        text = "; ".join(f"{claim.claim.lower()}: {claim.verdict}" for claim in found)
        skills = [
            entry["mean"]
            for measures in summary["observables"].values()
            if (entry := measures.get("skill_truth_mechanistic")) and entry["mean"] == entry["mean"]
        ]
        if question == "RQ1" and variant != MECHANISTIC and skills:
            text += (
                f"; mean skill against the fitted A on the truth {sum(skills) / len(skills):+.3g} "
                "(positive: better than A)"
            )
        answers.append((label, text + "."))
    return answers
