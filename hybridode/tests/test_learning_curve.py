"""The learning curve over the amount of data: the shares of the training patients and the runs on them."""

import json
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.data.config import DataConfig
from hybridode.setup.config import LearningConfig, override_learning_config
from hybridode.tuning.learning_curve import UNUSED, learning_curve, plot_learning_curve, share_of_training
from hybridode.tuning.space import read_tuning_config
from hybridode.tuning.study import run_study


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
    directory = run_study(small_config, tiny, read_tuning_config(path))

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
