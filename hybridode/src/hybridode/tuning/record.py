"""The launch record of a study: goal, change, evidence, failures and verdict on one page.

A change to the setting is adopted or rejected on the strength of a study, and the reason has to
be findable later. The record is generated from the files of the study, so it cannot say anything
the study does not hold; only the verdict is given by the user, and a rejected candidate gets the
same record with the opposite verdict.
"""

import json
import tomllib
from pathlib import Path

import numpy as np

from hybridode.tuning.space import applicable, read_tuning_config
from hybridode.tuning.study import best_trial, envelope, failures, numerics_choice, read_study, trial_of

VERDICTS = ("adopt", "reject", "open")


def write_record(directory: Path, verdict: str = "open", trial: int | None = None) -> Path:
    """Writes `record.md` of a study, about twenty lines, and returns its path.

    Args:
        directory: The study.
        verdict: `adopt` or `reject`, the decision of the user, or `open` while it is not taken.
        trial: The trial the record is about, by default the best one; a round which chooses another trial
            than the lowest loss (numerics) names it.

    Raises:
        ValueError: The verdict is none of `VERDICTS`.
    """
    if verdict not in VERDICTS:
        raise ValueError(f"the verdict must be one of {VERDICTS}, not {verdict!r}")
    study, tuning = read_study(directory), read_tuning_config(directory / "tuning.toml")
    base = tomllib.loads((directory / "network.toml").read_text())
    best = trial_of(study, trial)
    kind = "best" if best is None or best is best_trial(study) else "chosen"
    counts = failures(study)
    n_failed = sum(counts.values())
    lines = [
        f"# {study['name']}: {study['variant']} on {study['data']}, network {study['network']}",
        "",
        f"- Goal: {study['goal']}",
        f"- Verdict: **{verdict}**",
        f"- Budget: {_budget(study)}, "
        + ("no time limit" if tuning.time_limit is None else f"time limit {tuning.time_limit:g} s")
        + f" per trial, sampler seed {tuning.sampler_seed}",
        f"- Changed (role, range, before in the network file, {kind} trial):",
    ]
    for parameter in applicable(tuning, study["variant"]):
        before = _lookup(base, parameter.key)
        shown = (
            str(list(parameter.values))
            if parameter.kind == "choice"
            else f"{parameter.low:g} to {parameter.high:g}"
        )
        after = "none finished" if best is None else _show(best["values"][parameter.key])
        lines.append(f"  - `{parameter.key}` ({parameter.role}, {shown}): {before} -> {after}")
    for arm in tuning.arms:
        lines.append(
            f"  - arm `{arm.name}` (scientific): "
            + ", ".join(f"`{k}` = {_show(v)}" for k, v in arm.values.items())
        )
    lines.append("- Fixed in this study (a caveat of the conclusion): " + _fixed(tuning.fixed, base))
    if best is None:
        lines.append("- Result: no trial finished")
    else:
        lines.append(
            f"- Result: {kind} trial {best['trial']}, selection loss {best['select_loss']:.4g} on the "
            f"validation patients (one seed; criterion `{_criterion(directory, best['trial'])}`)"
        )
    cells = envelope(study)
    if len(cells) > 1:
        lines.append("- Best trial of each scientific cell (the lower envelope; trials, failed):")
        for cell in cells:
            name = cell["arm"] or ", ".join(
                f"{key.split('.')[-1]} {_show(value)}" for key, value in cell["values"].items()
            )
            best_loss = "none finished" if cell["best"] is None else f"{cell['best']:.4g}"
            lines.append(f"  - {name}: {best_loss} ({cell['trials']}, {cell['failed']})")
    lines.append(f"- Evidence: {_evidence(directory, best)}")
    lines.append(
        f"- Failed trials: {n_failed} of {len(study['trials'])} ("
        + ", ".join(f"{name} {count}" for name, count in counts.items())
        + ")"
    )
    steps = [trial["solver_steps"] for trial in study["trials"] if trial.get("solver_steps")]
    if steps:
        consistent = [
            trial["self_consistency"]
            for trial in study["trials"]
            if trial.get("self_consistency") is not None
        ]
        lines.append(
            f"- Solver: up to {max(s['max'] for s in steps)} steps for one patient, largest difference "
            f"to a solve at a tenth of the tolerances {max(consistent):.2g} of the scale"
        )
    if tuning.consistency is not None:
        lines.extend(_numerics_lines(study, tuning.consistency))
    lines.append("- The validation numbers are optimistic, because the choice was made on them.")
    path = directory / "record.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def _numerics_lines(study: dict, consistency: float) -> list[str]:
    """The decision of a numerics study: the consistent solver settings and the cheapest of them."""
    entries = numerics_choice(study, consistency)
    lines = [
        f"- Solver setting (decided by self-consistency at most {consistency:g} of the scale, then by the "
        "fewest solver steps; not by the validation loss): medians over the trials of a cell"
    ]
    for entry in entries:
        name = entry["arm"] or ", ".join(
            f"{key.split('.')[-1]} {_show(value)}" for key, value in entry["values"].items()
        )
        if entry["steps"] is None:
            lines.append(f"  - {name}: no trial finished")
            continue
        mark = "chosen" if entry["chosen"] else ("consistent" if entry["consistent"] else "not consistent")
        lines.append(
            f"  - {name}: difference {entry['self_consistency']:.2g}, {entry['steps']:.0f} steps ({mark})"
        )
    if not any(entry["chosen"] for entry in entries):
        lines.append("  - no setting is consistent: stricter tolerances than the space are needed")
    return lines


def _budget(study: dict) -> str:
    """The trials of the study, with the trials in each of its scientific cells."""
    budget = study["budget"]
    cells = budget.get("cells", 1)
    if cells <= 1:
        return f"{budget['trials']} trials"
    return f"{budget['trials']} trials in {cells} scientific cells ({budget['trials'] / cells:g} per cell)"


def _lookup(raw: dict, key: str) -> str:
    """The value of a quantity in a parsed network file, or the note that the file has none."""
    for part in key.split("."):
        if not isinstance(raw, dict) or part not in raw:
            return "(default)"
        raw = raw[part]
    return _show(raw)


def _show(value: object) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _fixed(fixed: dict, base: dict) -> str:
    if not fixed:
        return "nothing fixed by the study; everything else as in the network file"
    return ", ".join(f"`{key}` = {_show(value)} (was {_lookup(base, key)})" for key, value in fixed.items())


def _criterion(directory: Path, trial: int) -> str:
    record = json.loads((directory / f"trial-{trial:03d}" / "run.json").read_text())
    return record["checkpoint"]["criterion"]


def _evidence(directory: Path, best: dict | None) -> str:
    """The spread over seeds of the best trial, or the note that it was not repeated."""
    if best is None:
        return "none"
    path = directory / f"repeat-{best['trial']:03d}.json"
    if not path.is_file():
        return "one seed only, not repeated"
    loss = json.loads(path.read_text())["select_loss"]
    if loss["n"] == 0:
        return "every repetition failed"
    spread = "" if loss["std"] is None else f" +- {loss['std']:.2g}"
    return (
        f"{loss['n']} seeds of trial {best['trial']}: selection loss {loss['mean']:.4g}{spread} "
        f"(from {loss['min']:.4g} to {loss['max']:.4g}); the study had {np.round(best['select_loss'], 4)}"
    )
