"""A study: the trials of a search space, each one a run, with the failures counted and classified.

A study is the unit of the tuning protocol: one goal, one search space, one budget. Its directory
holds the files it started from (`data.toml`, `network.toml`, `tuning.toml`), one run per trial
(`trial-000`, ...) and `study.json` with one entry per trial, rewritten after every trial.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from hybridode.data.config import DataConfig, override_data_config
from hybridode.data.dataset import SyntheticData
from hybridode.data.io import dataset, runs_dir
from hybridode.setup.config import LearningConfig, check_trained, override_learning_config
from hybridode.setup.io.runs import new_run, update_record
from hybridode.tuning.fit import TrialTimeout
from hybridode.tuning.numerics import check_numerics
from hybridode.tuning.space import TuningConfig, cells, plan
from hybridode.tuning.train import train_run

logger = logging.getLogger(__name__)

#: why a trial can fail: the loss is not finite, the solver needs more steps than allowed,
#: the time limit has passed. Any other error is a bug and is raised.
FAILURES = ("nan", "step_limit", "timeout")


def classify(error: BaseException) -> str | None:
    """The class of failure of a trial, one of `FAILURES`; `None` for an error which is no failure."""
    if isinstance(error, TrialTimeout):
        return "timeout"
    if isinstance(error, FloatingPointError):
        return "nan"
    # diffrax raises it inside the compiled solve, where it is not an exception of its own type
    if "maximum number of solver steps" in str(error):
        return "step_limit"
    return None


def run_trial(
    directory: Path,
    data: DataConfig,
    learning: LearningConfig,
    synthetic: SyntheticData,
    variant: str,
    time_limit: float | None,
) -> dict:
    """Trains in the directory of a run and describes what came out; a failure is recorded, not raised.

    Returns:
        `status` (`ok` or `failed`), the `failure` class, `seconds`, and for a run which finished the
        `select_loss` and `valid_loss` of its checkpoint, the `solver_steps` and the `self_consistency`
        (the largest difference to a solve at a tenth of the tolerances, in units of the scale).

    Raises:
        Exception: An error which is not a failure (`classify` gives `None`).
    """
    started = time.monotonic()
    entry: dict = {"status": "ok", "failure": None}
    try:
        train_run(directory, data, learning, synthetic, variant, time_limit)
        checkpoint = json.loads((directory / "run.json").read_text())["checkpoint"]
        entry |= {"select_loss": checkpoint["select_loss"], "valid_loss": checkpoint["valid_loss"]}
        numerics = check_numerics(directory)
        if numerics is not None:
            update_record(directory, numerics=numerics)
            entry |= {"solver_steps": numerics["steps"], "self_consistency": numerics["max_difference"]}
    except Exception as error:
        failure = classify(error)
        if failure is None:
            raise
        logger.warning("%s failed: %s", directory.name, failure)
        entry |= {"status": "failed", "failure": failure, "message": str(error).splitlines()[0][:200]}
    entry["seconds"] = round(time.monotonic() - started, 1)
    update_record(directory, **entry)
    return entry


def run_study(
    data: DataConfig,
    learning: LearningConfig,
    tuning: TuningConfig,
    variant: str,
    regenerate: bool = False,
) -> Path:
    """Runs the trials of a study and returns its directory.

    Every trial trains the network of `learning` with the sampled values and the fixed ones of
    `tuning` in place of its own, on the training patients, and is judged by its selection loss on
    the validation patients; the test patients are not used. A trial which fails is counted and
    the study goes on.

    Args:
        data: What is learned.
        learning: The network and its training, which the trials change; a trial starts from the
            text of it, so a configuration which was changed in memory only (not through
            `override_learning_config`) is not what the trials run.
        tuning: The search space and the budget.
        variant: Which model is trained, one of `config.TRAINED`.
        regenerate: Simulate the data again even if their file exists.
    """
    check_trained(variant)
    synthetic = dataset(data, regenerate)
    # check the whole study before the first trial trains
    planned = plan(tuning, variant)
    grid = cells(tuning, variant)
    # a quantity of `[numerics]` belongs to the data file, every other to the network file
    settings = []
    for trial in planned:
        both = {**tuning.fixed, **trial.values}
        numerics = {key: value for key, value in both.items() if key.startswith("numerics.")}
        network = {key: value for key, value in both.items() if key not in numerics}
        settings.append(
            (
                override_data_config(data, numerics) if numerics else data,
                override_learning_config(learning, network),
            )
        )
    started = datetime.now().astimezone()
    name = f"{tuning.name}-{started:%Y%m%d-%H%M%S}"
    directory = runs_dir() / data.name / learning.name / "studies" / variant / name
    directory.mkdir(parents=True)
    (directory / "data.toml").write_text(data.text)
    (directory / "network.toml").write_text(learning.text)
    (directory / "tuning.toml").write_text(tuning.text)
    trials: list[dict] = []
    summary = {
        "name": tuning.name,
        "goal": tuning.goal,
        "data": data.name,
        "network": learning.name,
        "variant": variant,
        "started": started.isoformat(timespec="seconds"),
        "budget": {
            "trials": len(planned),
            "trials_per_cell": tuning.trials_per_cell,
            "cells": len(grid),
            "time_limit": tuning.time_limit,
            "sampler_seed": tuning.sampler_seed,
        },
        "cells": [{"cell": k, "arm": arm, "values": values} for k, (arm, values) in enumerate(grid)],
        "trials": trials,
    }
    for i, (trial, (trial_data, trial_learning)) in enumerate(zip(planned, settings, strict=True)):
        run = new_run(trial_data, trial_learning, variant, directory=directory / f"trial-{i:03d}")
        update_record(run, study=tuning.name, trial=i, values=trial.values, cell=trial.cell, arm=trial.arm)
        entry = run_trial(run, trial_data, trial_learning, synthetic, variant, tuning.time_limit)
        trials.append({"trial": i, "cell": trial.cell, "arm": trial.arm, "values": trial.values} | entry)
        (directory / "study.json").write_text(json.dumps(summary, indent=2) + "\n")
        logger.info("trial %d of %d: %s", i + 1, len(planned), entry["failure"] or entry["select_loss"])
    return directory


def read_study(directory: Path) -> dict:
    """The `study.json` of a study, with its trials."""
    return json.loads((directory / "study.json").read_text())


def failures(study: dict) -> dict[str, int]:
    """The number of failed trials of a study by class, every class of `FAILURES` listed."""
    counts = dict.fromkeys(FAILURES, 0)
    for trial in study["trials"]:
        if trial["failure"]:
            counts[trial["failure"]] += 1
    return counts


def best_trial(study: dict) -> dict | None:
    """The trial with the lowest selection loss of those which finished, `None` if none did."""
    finished = [trial for trial in study["trials"] if trial["status"] == "ok"]
    return min(finished, key=lambda trial: trial["select_loss"]) if finished else None


def trial_of(study: dict, trial: int | None = None) -> dict | None:
    """The trial with this number, or the best one of the study where none is named (`None` if none did)."""
    return best_trial(study) if trial is None else study["trials"][trial]


def envelope(study: dict) -> list[dict]:
    """The best trial of every scientific cell: the lower envelope which compares the scientific values.

    The mean over the nuisance values would penalize a setting whose nuisance space is harder to hit; the best
    trial of the cell is what the setting can do when its nuisance quantities are tuned
    (`04-model-tuning.md` 3.3).

    Returns:
        One entry per cell, in the order of the study: `cell`, `arm`, `values` (its scientific values),
        `trials`, `failed`, and `best` (the lowest selection loss of its finished trials, `None` if none).
    """
    result = []
    for cell in study.get("cells", [{"cell": 0, "arm": None, "values": {}}]):
        mine = [trial for trial in study["trials"] if trial.get("cell", 0) == cell["cell"]]
        losses = [trial["select_loss"] for trial in mine if trial["status"] == "ok"]
        result.append(
            cell
            | {
                "trials": len(mine),
                "failed": sum(trial["status"] == "failed" for trial in mine),
                "best": min(losses) if losses else None,
            }
        )
    return result


def numerics_choice(study: dict, consistency: float) -> list[dict]:
    """The solver settings of a numerics study, each with its self-consistency and cost, and the chosen one.

    The setting is decided by self-consistency against a solve at a tenth of the tolerances at a tolerable
    number of steps, not by the lowest validation loss (`04-model-tuning.md` 4.1): a loose solver can
    lower the loss by changing what the model is. A cell is consistent if the median over its finished
    trials of the largest difference is at most `consistency`; the chosen cell is the consistent one with
    the fewest solver steps, the median over its trials of the mean steps of a patient.

    Args:
        study: A study, `read_study`.
        consistency: The largest difference, in units of the scale of the observables.

    Returns:
        One entry per cell: `cell`, `values`, `self_consistency` and `steps` (the medians, `None` if no
        trial finished with a solver), `consistent` and `chosen`.
    """
    result = []
    for cell in study.get("cells", [{"cell": 0, "arm": None, "values": {}}]):
        done = [
            trial
            for trial in study["trials"]
            if trial.get("cell", 0) == cell["cell"] and trial.get("self_consistency") is not None
        ]
        difference = float(np.median([trial["self_consistency"] for trial in done])) if done else None
        steps = float(np.median([trial["solver_steps"]["mean"] for trial in done])) if done else None
        result.append(
            cell
            | {
                "self_consistency": difference,
                "steps": steps,
                "consistent": difference is not None and difference <= consistency,
                "chosen": False,
            }
        )
    consistent = [entry for entry in result if entry["consistent"]]
    if consistent:
        min(consistent, key=lambda entry: entry["steps"])["chosen"] = True
    return result
