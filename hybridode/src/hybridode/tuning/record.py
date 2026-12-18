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

from hybridode.tuning.space import read_tuning_config
from hybridode.tuning.study import best_trial, failures, read_study

VERDICTS = ("adopt", "reject", "open")


def write_record(directory: Path, verdict: str = "open") -> Path:
    """Writes `record.md` of a study, about twenty lines, and returns its path.

    Args:
        directory: The study.
        verdict: `adopt` or `reject`, the decision of the user, or `open` while it is not taken.

    Raises:
        ValueError: The verdict is none of `VERDICTS`.
    """
    if verdict not in VERDICTS:
        raise ValueError(f"the verdict must be one of {VERDICTS}, not {verdict!r}")
    study, tuning = read_study(directory), read_tuning_config(directory / "tuning.toml")
    base = tomllib.loads((directory / "network.toml").read_text())
    best = best_trial(study)
    counts = failures(study)
    n_failed = sum(counts.values())
    lines = [
        f"# {study['name']}: {study['variant']} on {study['data']}, network {study['network']}",
        "",
        f"- Goal: {study['goal']}",
        f"- Verdict: **{verdict}**",
        f"- Budget: {tuning.trials} trials, "
        + ("no time limit" if tuning.time_limit is None else f"time limit {tuning.time_limit:g} s")
        + f" per trial, sampler seed {tuning.sampler_seed}",
        "- Changed (role, range, before in the network file, best trial):",
    ]
    for parameter in tuning.space:
        before = _lookup(base, parameter.key)
        shown = (
            str(list(parameter.values))
            if parameter.kind == "choice"
            else f"{parameter.low:g} to {parameter.high:g}"
        )
        after = "none finished" if best is None else _show(best["values"][parameter.key])
        lines.append(f"  - `{parameter.key}` ({parameter.role}, {shown}): {before} -> {after}")
    lines.append("- Fixed in this study (a caveat of the conclusion): " + _fixed(tuning.fixed, base))
    if best is None:
        lines.append("- Result: no trial finished")
    else:
        lines.append(
            f"- Result: best trial {best['trial']}, selection loss {best['select_loss']:.4g} on the "
            f"validation patients (one seed; criterion `{_criterion(directory, best['trial'])}`)"
        )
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
    lines.append("- The validation numbers are optimistic, because the choice was made on them.")
    path = directory / "record.md"
    path.write_text("\n".join(lines) + "\n")
    return path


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
