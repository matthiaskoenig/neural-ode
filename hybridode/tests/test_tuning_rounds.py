"""A round of the tuning, the setting it hands on, the chain of rounds and the learning curve."""

import json
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.data.config import DataConfig, read_data_config
from hybridode.setup.config import LearningConfig, override_learning_config, read_learning_config
from hybridode.tuning import rounds
from hybridode.tuning.learning_curve import UNUSED, learning_curve, plot_learning_curve, share_of_training
from hybridode.tuning.rounds import chosen_trial, run_round, trial_table
from hybridode.tuning.space import TuningConfig, read_tuning_config
from hybridode.tuning.study import read_study, run_study


def _trial(
    trial: int, cell: int, loss: float | None, consistency: float | None = None, steps: float = 10
) -> dict:
    done = loss is not None
    return {
        "trial": trial,
        "cell": cell,
        "status": "ok" if done else "failed",
        "failure": None if done else "nan",
        "values": {"training.learning_rate": 0.01 * (trial + 1)},
        "select_loss": loss,
        "self_consistency": consistency,
        "solver_steps": None if consistency is None else {"mean": steps},
    }


def _config(consistency: float | None) -> TuningConfig:
    return TuningConfig("round", "g", 4, None, 0, (), consistency=consistency)


def test_a_round_hands_on_the_trial_with_the_lowest_loss() -> None:
    study = {"trials": [_trial(0, 0, 0.3), _trial(1, 0, 0.1), _trial(2, 0, None)]}
    chosen, note = chosen_trial(study, _config(None))
    assert chosen["trial"] == 1 and note is None
    with pytest.raises(ValueError, match="no trial"):
        chosen_trial({"trials": [_trial(0, 0, None)]}, _config(None))


def test_a_numerics_round_hands_on_the_consistent_setting_and_not_the_lowest_loss() -> None:
    cells = [{"cell": k, "arm": f"c{k}", "values": {}} for k in range(2)]
    study = {
        "cells": cells,
        "trials": [
            _trial(0, 0, 0.001, consistency=0.5, steps=10),  # the lowest loss, but loose
            _trial(1, 1, 0.05, consistency=0.002, steps=60),
            _trial(2, 1, 0.04, consistency=0.004, steps=62),
        ],
    }
    chosen, note = chosen_trial(study, _config(0.01))
    assert chosen["trial"] == 2 and note is None  # the better of the two trials of the consistent cell
    # none is consistent: the most consistent is handed on, and the note says so
    chosen, note = chosen_trial(study, _config(1e-6))
    assert chosen["trial"] == 2 and note is not None and "no solver setting is consistent" in note


def test_the_table_lists_every_trial_with_its_failure() -> None:
    header, rows = trial_table({"trials": [_trial(0, 0, 0.25), _trial(1, 0, None)]})
    assert header == ["trial", "training.learning_rate", "status", "selection loss"]
    assert rows == [["0", "0.01", "ok", "0.25"], ["1", "0.02", "nan", "-"]]


def test_rounds_follow_each_other_with_the_setting_of_the_round_before(
    small_config: DataConfig, small_learning: LearningConfig, tmp_path: Path
) -> None:
    """A numerics round chooses the tolerances; the next round trains with them, from its network."""
    values = {"training.adam_steps": 40, "training.lbfgs_steps": 3, "training.eval_every": 20}
    tiny = override_learning_config(small_learning, {**values, "training.batch_size": 16})
    numerics = tmp_path / "numerics.toml"
    numerics.write_text(
        'name = "numerics"\ngoal = "g"\n[budget]\ntrials_per_cell = 1\n[decision]\nself_consistency = 5.0\n'
        '[[arms]]\nname = "loose"\n"numerics.rtol" = 1e-2\n'
        '[[arms]]\nname = "strict"\n"numerics.rtol" = 1e-5\n'
        '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e-3\nhigh = 3e-2\n'
        '[fixed]\n"training.select" = "mse"\n'
    )
    capacity = tmp_path / "capacity.toml"
    capacity.write_text(
        'name = "capacity"\ngoal = "g"\n[budget]\ntrials = 2\n'
        '[space."network.width"]\nrole = "scientific"\nkind = "choice"\nvalues = [8, 16]\n'
        '[fixed]\n"training.select" = "mse"\n'
    )
    first = run_round(small_config, tiny, read_tuning_config(numerics), "d_neural_ode", n_seeds=2)
    study = read_study(first.directory)
    assert first.record.name == "record.md" and first.repeated["select_loss"]["n"] == 2
    assert {path.name for path in first.figures} >= {"axis-arms.png", "learning-curves.png"}
    # the setting of the chosen trial: its tolerances in the data file, its sampled values in the network file
    assert first.data.numerics.rtol == study["trials"][first.trial]["values"]["numerics.rtol"]
    trial = first.directory / f"trial-{first.trial:03d}"
    assert read_data_config(trial / "data.toml").numerics == first.data.numerics
    assert (
        first.learning.training.learning_rate
        == read_learning_config(trial / "network.toml").training.learning_rate
    )

    second = run_round(first.data, first.learning, read_tuning_config(capacity), "d_neural_ode", n_seeds=2)
    assert second.directory != first.directory
    # every trial of the second round trains with the tolerances which the first round chose
    for index in range(2):
        data = read_data_config(second.directory / f"trial-{index:03d}" / "data.toml")
        assert data.numerics == first.data.numerics
        network = read_learning_config(second.directory / f"trial-{index:03d}" / "network.toml")
        assert network.training.learning_rate == first.learning.training.learning_rate
    assert second.data.numerics == first.data.numerics
    # the data file stays the one of the start: its path to the model leads where it did
    assert second.data.model.path == small_config.model.path == first.data.model.path


def test_the_repetition_the_figures_and_the_record_follow_the_chosen_trial(
    small_config: DataConfig,
    small_learning: LearningConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A numerics round hands on a trial which is not the lowest loss: that one is repeated and recorded."""
    values = {"training.adam_steps": 40, "training.lbfgs_steps": 3, "training.eval_every": 20}
    tiny = override_learning_config(small_learning, {**values, "training.batch_size": 16})
    path = tmp_path / "numerics.toml"
    path.write_text(
        'name = "numerics"\ngoal = "g"\n[budget]\ntrials_per_cell = 1\n[decision]\nself_consistency = 5.0\n'
        '[[arms]]\nname = "loose"\n"numerics.rtol" = 1e-2\n'
        '[[arms]]\nname = "strict"\n"numerics.rtol" = 1e-5\n'
        '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e-3\nhigh = 3e-2\n'
        '[fixed]\n"training.select" = "mse"\n'
    )

    def worst(study: dict, _tuning: TuningConfig) -> tuple[dict, None]:
        finished = [t for t in study["trials"] if t["status"] == "ok"]
        return max(finished, key=lambda trial: trial["select_loss"]), None

    monkeypatch.setattr(rounds, "chosen_trial", worst)
    result = run_round(small_config, tiny, read_tuning_config(path), "d_neural_ode", n_seeds=2)
    study = read_study(result.directory)
    best = min((t for t in study["trials"] if t["status"] == "ok"), key=lambda t: t["select_loss"])
    assert result.trial != best["trial"]
    assert result.repeated["trial"] == result.trial
    assert (result.directory / f"repeat-{result.trial:03d}.json").is_file()
    assert not (result.directory / f"repeat-{best['trial']:03d}.json").exists()
    assert f"chosen trial {result.trial}" in result.record.read_text()


def test_share_of_the_training_patients() -> None:
    split = np.array(["train"] * 10 + ["valid"] * 2 + ["test"] * 2)
    half = share_of_training(split, 0.5)
    assert (half == "train").sum() == 5 and (half == UNUSED).sum() == 5
    # the patients of the validation and the test are the same in every share
    assert np.array_equal(half[10:], split[10:])
    # the shares are nested: a larger one contains every smaller one
    smaller = share_of_training(split, 0.3)
    assert (smaller == "train").sum() == 3
    assert set(np.flatnonzero(smaller == "train")) <= set(np.flatnonzero(half == "train"))
    assert np.array_equal(share_of_training(split, 1.0), split)
    assert split.dtype == np.dtype("<U5") and half.dtype != split.dtype  # the new label needs room
    for bad in (0, -0.5, 1.5):
        with pytest.raises(ValueError, match="in \\(0, 1\\]"):
            share_of_training(split, bad)
    with pytest.raises(ValueError, match="keeps 1 of 10"):
        share_of_training(split, 0.1)


def test_learning_curve(
    small_config: DataConfig, small_learning: LearningConfig, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    """The best trial on growing shares: the runs see the patients of their share, and only those."""
    tiny = override_learning_config(
        small_learning,
        {
            "training.adam_steps": 40,
            "training.lbfgs_steps": 3,
            "training.eval_every": 20,
            "training.batch_size": 16,
        },
    )
    text = (
        'name = "tiny"\ngoal = "a test"\n[budget]\ntrials = 1\ntime_limit = 600\n'
        '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e-3\nhigh = 3e-2\n'
        '[fixed]\n"training.select" = "mse"\n'
    )
    path = tmp_path / "study.toml"
    path.write_text(text)
    directory = run_study(small_config, tiny, read_tuning_config(path), "b_simple_nn")

    result = learning_curve(directory, shares=(0.5, 1.0), n_seeds=2)
    assert result["trial"] == 0 and result["seeds"] == [0, 1]
    half, whole = result["points"]
    assert half["n_train"] < whole["n_train"]
    assert half["n_train"] == round(0.5 * whole["n_train"])
    for point in (half, whole):
        assert point["failed"] == 0
        for key in ("train_loss", "valid_loss", "select_loss"):
            assert np.isfinite(point[key]["mean"]) and point[key]["std"] >= 0
    assert json.loads((directory / "learning-curve-000.json").read_text()) == result

    # the runs trained on the patients of their share, with the seed of the repetition
    for share, point in ((0.5, half), (1.0, whole)):
        seed_directory = directory / "learning-curve-000" / f"share-{share:g}" / "seed-1"
        run = json.loads((seed_directory / "run.json").read_text())
        assert run["subjects"]["train"] == point["n_train"] and run["training_seed"] == 1
    figure = tmp_path / "curve.png"
    plot_learning_curve(figure, result, "a test")
    (axis,) = drawn["curve.png"].axes
    shares = [point["n_train"] for point in result["points"] if point["train_loss"]["mean"] is not None]
    assert len(axis.containers) == 2  # the training and the validation patients
    for container, key in zip(axis.containers, ("train_loss", "valid_loss"), strict=True):
        assert list(container.lines[0].get_xdata()) == shares
        means = [point[key]["mean"] for point in result["points"] if point["train_loss"]["mean"] is not None]
        np.testing.assert_allclose(np.asarray(container.lines[0].get_ydata(), dtype=float), means)
        assert container.get_label() in ("training patients", "validation patients")

    with pytest.raises(ValueError, match="increasing"):
        learning_curve(directory, shares=(1.0, 0.5))
