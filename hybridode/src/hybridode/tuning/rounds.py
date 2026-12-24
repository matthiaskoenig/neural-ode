"""A round of the tuning: a study with its repetition, figures and record, and the setting it hands on.

The tuning protocol is a sequence of rounds, each with one question (the rounds `01_numerics` to
`04_capacity` of `configs/tuning.toml`), and every round starts from the setting which the one before it
chose. `run_round` is one round and returns that setting, so that the next round is
`run_round(previous.data, previous.learning, ...)`.
"""

from dataclasses import dataclass
from pathlib import Path

from hybridode.data.config import DataConfig, override_data_config, read_data_config
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.tuning.record import write_record
from hybridode.tuning.repeat import repeat
from hybridode.tuning.space import TuningConfig
from hybridode.tuning.study import best_trial, numerics_choice, read_study, run_study
from hybridode.tuning.study_plots import plot_study


@dataclass(frozen=True)
class Round:
    """What a round of the tuning produced.

    Attributes:
        directory: The study, with its trials, figures and `record.md`.
        trial: The trial whose setting the round hands on.
        data: The data file the round started from, with the tolerances of that trial, which a numerics round
            chooses.
        learning: The network file of that trial, with its sampled values in place of those it started from.
        repeated: The repetition of the best trial over seeds (`repeat`).
        figures: The figures of the study (`plot_study`).
        record: The launch record of the study, with the verdict still open.
        note: What the reader has to know about the choice, `None` for an ordinary one.
    """

    directory: Path
    trial: int
    data: DataConfig
    learning: LearningConfig
    repeated: dict
    figures: tuple[Path, ...]
    record: Path
    note: str | None = None


def chosen_trial(study: dict, tuning: TuningConfig) -> tuple[dict, str | None]:
    """The trial whose setting a round hands on, and a note if the choice is not an ordinary one.

    A round chooses the trial with the lowest selection loss. A numerics round does not (`04-model-tuning.md`
    4.1): it chooses the solver setting which is consistent with the fewest steps, and hands on the best
    trial of that setting. If no setting is consistent, the most consistent one is handed on, and the note
    says so.

    Raises:
        ValueError: No trial of the study finished.
    """
    if tuning.consistency is None:
        best = best_trial(study)
        if best is None:
            raise ValueError("no trial of the study finished")
        return best, None
    entries = numerics_choice(study, tuning.consistency)
    note = None
    chosen = next((entry for entry in entries if entry["chosen"]), None)
    if chosen is None:
        measured = [entry for entry in entries if entry["self_consistency"] is not None]
        if not measured:
            raise ValueError("no trial of the study finished")
        chosen = min(measured, key=lambda entry: entry["self_consistency"])
        note = (
            f"no solver setting is consistent at most {tuning.consistency:g} of the scale: stricter "
            "tolerances than the space are needed; the most consistent setting is handed on"
        )
    trials = [t for t in study["trials"] if t.get("cell", 0) == chosen["cell"] and t["status"] == "ok"]
    return min(trials, key=lambda trial: trial["select_loss"]), note


def run_round(
    data: DataConfig, learning: LearningConfig, tuning: TuningConfig, variant: str, n_seeds: int
) -> Round:
    """Runs one round: the study, the repetition of its chosen trial, the figures and the record.

    Args:
        data: The data file the round starts from (the one of the round before).
        learning: The network file the round starts from (the one of the round before).
        tuning: The search space and the budget of the round.
        variant: Which model is trained, one of `config.TRAINED`.
        n_seeds: Seeds of the repetition of the chosen trial.

    Returns:
        The study and the setting to hand on, see `Round`.

    Raises:
        ValueError: No trial of the study finished.
    """
    directory = run_study(data, learning, tuning, variant=variant)
    study = read_study(directory)
    chosen, note = chosen_trial(study, tuning)
    # the trial which is handed on is the one which is repeated, drawn and recorded, not the lowest loss
    repeated = repeat(
        directory, n_seeds=n_seeds, trial=chosen["trial"]
    )  # before the figures: its spread is a band
    figures = plot_study(directory, chosen["trial"])
    record = write_record(directory, trial=chosen["trial"])
    trial = directory / f"trial-{chosen['trial']:03d}"
    # the tolerances are carried over to the data file this round started from, not read back from the copy in
    # the trial, whose path to the model file leads nowhere from the directory of the trial
    solver = read_data_config(trial / "data.toml").numerics
    numerics = {f"numerics.{key}": getattr(solver, key) for key in ("rtol", "atol", "max_steps")}
    return Round(
        directory,
        chosen["trial"],
        override_data_config(data, numerics),
        read_learning_config(trial / "network.toml"),
        repeated,
        tuple(figures),
        record,
        note,
    )


def trial_table(study: dict) -> tuple[list[str], list[list[str]]]:
    """The header and the rows of the table of all trials: the quantities of the round, status and loss."""
    keys = list(study["trials"][0]["values"]) if study["trials"] else []
    rows = []
    for trial in study["trials"]:
        values = [
            f"{trial['values'][key]:.3g}"
            if isinstance(trial["values"][key], float)
            else str(trial["values"][key])
            for key in keys
        ]
        loss = "-" if trial.get("select_loss") is None else f"{trial['select_loss']:.4g}"
        rows.append([str(trial["trial"]), *values, trial["failure"] or trial["status"], loss])
    return ["trial", *keys, "status", "selection loss"], rows
