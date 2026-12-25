"""The Cross-Variant Comparison Report: two comparisons against variant A, never one list.

The surrogates B to E are compared with A as the reference they approximate; the hybrids F to I will be
compared with the refitted A as the baseline they must beat, which is a second section of the same report,
prepared and empty until such a variant exists. One row per variant, from the Single-Variant Reports of the
variants, which must hold the same data, the same split and the same device. A report marked as a
demonstration is left out and listed, so that a run with a reduced budget never stands in a comparison.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from hybridode.reporting.evaluation_section import SEED_HEADING
from hybridode.reporting.pdf import write_pdf
from hybridode.reporting.summary_report import report_folder
from hybridode.reporting.text import number, spread, table
from hybridode.setup.variants import MECHANISTIC, PLANNED, SURROGATES

#: the measure of the accuracy of a row, per observable: the normalized RMSE against the truth
ACCURACY = "nrmse_truth"
SAME = ("data", "dataset_hash", "split_seed", "regime", "observed", "device")


def _load(path: Path) -> dict:
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) | {"path": path}


def _capacity(documents: list[dict]) -> str:
    """What the trained variants were matched by, from their configurations."""
    networks = [d["model"]["network"] for d in documents if d["model"]["network"]]
    if not networks:
        return "no trained variant"
    if len({(n["width"], n["depth"]) for n in networks}) == 1:
        return (
            f"matched by architecture (width {networks[0]['width']}, depth {networks[0]['depth']}); the "
            "parameter counts differ, as the variants differ in structure"
        )
    return "not matched: width and depth differ between the variants, see the parameter counts"


def _link(document: dict, folder: Path) -> str:
    """The link from the comparison in `folder` to the values of every seed in the report of a variant."""
    path = Path(os.path.relpath(document["path"], folder)).as_posix()
    return f"[{document['variant']}]({path}#{SEED_HEADING.lower().replace(' ', '-')})"


def _accuracy_table(documents: list[dict], folder: Path) -> list[str]:
    names = list(documents[0]["summary"]["observables"])
    return table(
        ["variant", *[f"normalized RMSE {name}" for name in names], "per-seed values"],
        [
            [
                d["variant"],
                *[spread(d["summary"]["observables"][name].get(ACCURACY), ".3f") for name in names],
                _link(d, folder),
            ]
            for d in documents
        ],
    )


def _cost_table(documents: list[dict]) -> list[str]:
    rows = []
    for d in documents:
        numbers = d["summary"]["evaluation"]
        predict = numbers.get("runtime.predict_seconds_per_patient")
        speedup = numbers.get("surrogate.speed.speedup")
        seconds = d["tuning_spent"]["final_training_seconds"]
        spent = d["tuning_spent"]
        rows.append(
            [
                d["variant"],
                spread(numbers.get("information.model_parameters"), "d"),
                number(None if predict is None else 1000 * predict["mean"], ".3g"),
                spread(speedup, ".3g") if d["variant"] != MECHANISTIC else "reference",
                number(sum(seconds) / len(seconds) if seconds else None, ".3g"),
                spread(numbers.get("solver.evaluations.forward.mean"), ".0f"),
                (
                    ("fitted, not tuned" if numbers.get("information.k") else "fixed reference")
                    if d["variant"] == MECHANISTIC
                    else f"{spent['trials']} trials, {spent['seconds'] / 60:.1f} min"
                    + (", less tuned" if d["status"]["less_tuned"] else "")
                ),
                spread(numbers.get("surrogate.violations.share"), ".3f"),
            ]
        )
    return table(
        [
            "variant",
            "parameters k",
            "prediction per patient (ms)",
            "speed-up against A",
            "training or fit (s)",
            "solver evaluations, forward",
            "spent tuning budget",
            "share of patients with a violation",
        ],
        rows,
    )


def _verdicts(documents: list[dict]) -> list[str]:
    claims = list(dict.fromkeys(c["claim"] for d in documents for c in d["claims"]))
    rows = []
    for claim in claims:
        row = [claim]
        for d in documents:
            found = next((c["verdict"] for c in d["claims"] if c["claim"] == claim), "")
            row.append(found or "-")
        rows.append(row)
    return table(["claim", *[d["variant"] for d in documents]], rows)


def write_comparison(reports: list[Path], directory: Path | None = None, pdf: bool = True) -> Path:
    """Writes the Cross-Variant Comparison Report of the Single-Variant Reports of one case.

    Args:
        reports: The `report.md` files which `write_report` returned, one per variant.
        directory: Where the folder of the comparison is created, by default next to the folder of the
            first report.
        pdf: Whether `comparison.pdf` is written, which needs a local browser (`reporting.pdf`).

    Returns:
        The path of `comparison.md` in the folder `<time>--comparison--<data>`.

    Raises:
        ValueError: No report, a variant twice, or reports which differ in data, dataset, split, regime,
            observation or device (the fairness precondition), or only demonstrations.
        FileExistsError: A comparison of that name exists.
    """
    if not reports:
        raise ValueError("there is no report to compare")
    documents = [_load(path) for path in reports]
    variants = [d["variant"] for d in documents]
    if len(set(variants)) != len(variants):
        raise ValueError(f"a variant has two reports: {variants}")
    for key in SAME:
        if len({str(d[key]) for d in documents}) != 1:
            raise ValueError(f"the reports differ in {key}: the comparison needs the same trunk")
    left_out = [d for d in documents if d["status"]["demonstration"]]
    kept = [d for d in documents if not d["status"]["demonstration"]]
    if not kept:
        raise ValueError("every report is a demonstration: none may enter a comparison")
    order = (MECHANISTIC, *SURROGATES, *PLANNED)
    kept.sort(key=lambda d: order.index(d["variant"]) if d["variant"] in order else len(order))
    reference = next((d for d in kept if d["variant"] == MECHANISTIC), None)
    surrogates = [d for d in kept if d["variant"] in (MECHANISTIC, *SURROGATES)]
    first = kept[0]
    directory = reports[0].parent.parent if directory is None else directory
    created = datetime.now().astimezone()
    folder = report_folder(directory, created, "comparison", first["data"])
    lines = [
        f"# Comparison of the variants on {first['data']}",
        "",
        f"- created {created.isoformat(timespec='seconds')}, from the reports of "
        + ", ".join(f"`{d['path'].parent.name}`" for d in kept),
        f"- the same trunk for every row: dataset `{first['dataset_hash']}`, data regime `{first['regime']}` "
        f"(observed `{first['observed']}`), split seed {first['split_seed']}, device `{first['device']}`; "
        "timing is the time of a prediction after the compilation on this device, an order of magnitude "
        "and not a benchmark",
        "- a cell `a +- b` is the mean and the standard deviation over the final runs with the same seeds "
        "in every variant; the value of each run is behind the link in the last column; the "
        "spread holds the training seed only",
        "- there is no single ranking: the surrogates are compared with A as the reference they approximate, "
        "a claim about recalibration requires a matched refit of A",
    ]
    if left_out:
        lines.append(
            "- **left out as demonstrations**: "
            + "; ".join(f"{d['variant']} ({', '.join(d['status']['reasons'])})" for d in left_out)
        )
    lines += [
        "",
        "## 1. Purely data-driven surrogates B to E against A",
        "",
        "Role of A: the reference truth the surrogate approximates. The question: how accurately is the "
        "mechanistic model reproduced, how far does it extrapolate, how large is the speed-up (RQ1, RQ2, "
        "RQ4). Fairness: the same patients, the same split, the same device and the compiled prediction "
        "time.",
        "",
        *([] if reference else ["**There is no report of variant A: the rows have no reference.**", ""]),
        "### Accuracy per observable, against the truth on the test patients",
        "",
        *_accuracy_table(surrogates, folder),
        "### Complexity, cost, budget and structure",
        "",
        f"Capacity: {_capacity(surrogates)}.",
        "",
        *_cost_table(surrogates),
        "### Verdicts on the claims",
        "",
        *_verdicts(surrogates),
        "## 2. Mechanistic-neural hybrids F to I",
        "",
        "A comparison against recalibration requires a matched mechanistic fit. "
        "Does the learned part recover missing "
        "dynamics and improve held-out predictions (RQ1, RQ3, RQ4). The primary pair is the error and skill "
        "per observable with the plausibility of the learned term, the recovery rate Q and the "
        "identifiability; the structural gates are plausibility, recovery, identifiability and the export "
        "round trip.",
        "",
        "No hybrid variant is implemented yet: this section is prepared and empty. It takes the same trunk "
        "and the same columns as section 1, with the structural gates of the hybrids in place of the "
        "violation counts.",
        "",
        *table(
            [
                "variant",
                "error and skill against refitted A",
                "learned term plausible",
                "recovery Q",
                "gates",
            ],
            [[variant, "", "", "", ""] for variant in PLANNED],
        ),
    ]
    path = folder / "comparison.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if pdf:
        write_pdf(path)
    return path
