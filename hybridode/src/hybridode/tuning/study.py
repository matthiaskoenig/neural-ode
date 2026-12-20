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

from hybridode.data.config import DataConfig, override_data_config
from hybridode.data.dataset import Panel
from hybridode.data.io import dataset, runs_dir
from hybridode.setup.config import LearningConfig, check_output, check_variant, override_learning_config
from hybridode.setup.runs import new_run, update_record
from hybridode.tuning.fit import TrialTimeout
from hybridode.tuning.numerics import check_numerics
from hybridode.tuning.space import TuningConfig, sample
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
    panel: Panel,
    variant: str,
    output: str,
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
        train_run(directory, data, learning, panel, variant, output, time_limit)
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
    variant: str = "simple_nn",
    output: str = "pointwise",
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
        variant: How the network is used, one of `config.VARIANTS`.
        output: The output form of the SimpleNN-Surrogate.
        regenerate: Simulate the panel again even if its file exists.
    """
    check_output(output)
    kind = output if check_variant(variant) == "simple_nn" else variant
    panel = dataset(data, regenerate)
    # check the whole study before the first trial trains
    points = sample(tuning)
    # a quantity of `[numerics]` belongs to the data file, every other to the network file
    settings = []
    for values in points:
        both = {**tuning.fixed, **values}
        numerics = {key: value for key, value in both.items() if key.startswith("numerics.")}
        network = {key: value for key, value in both.items() if key not in numerics}
        settings.append(
            (
                override_data_config(data, numerics) if numerics else data,
                override_learning_config(learning, network),
            )
        )
    started = datetime.now().astimezone()
    directory = (
        runs_dir() / data.name / learning.name / "studies" / kind / f"{tuning.name}-{started:%Y%m%d-%H%M%S}"
    )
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
        "output": output,
        "started": started.isoformat(timespec="seconds"),
        "budget": {
            "trials": tuning.trials,
            "time_limit": tuning.time_limit,
            "sampler_seed": tuning.sampler_seed,
        },
        "trials": trials,
    }
    for i, (values, (trial_data, trial_learning)) in enumerate(zip(points, settings, strict=True)):
        run = new_run(trial_data, trial_learning, variant, output, directory=directory / f"trial-{i:03d}")
        update_record(run, study=tuning.name, trial=i, values=values)
        entry = run_trial(run, trial_data, trial_learning, panel, variant, output, tuning.time_limit)
        trials.append({"trial": i, "values": values} | entry)
        (directory / "study.json").write_text(json.dumps(summary, indent=2) + "\n")
        logger.info("trial %d of %d: %s", i + 1, tuning.trials, entry["failure"] or entry["select_loss"])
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
