"""The learning curve of the diagnosis."""

from pathlib import Path

from matplotlib.figure import Figure

from hybridode.tuning.diagnostics import plot_learning


def test_learning_curve(tmp_path: Path, drawn: dict[str, Figure]) -> None:
    log = [
        {"step": 0, "phase": "adam", "train": 1.0, "valid": 1.1},
        {"step": 10, "phase": "adam", "train": 0.5, "valid": 0.7},
        {"step": 12, "phase": "lbfgs", "train": 0.4, "valid": 0.6},
    ]
    plot_learning(tmp_path / "learning.png", log, "learning")
    (axis,) = drawn["learning.png"].axes
    training, validation = axis.lines[0], axis.lines[1]
    assert training.get_label() == "training patients" and validation.get_label() == "validation patients"
    assert list(training.get_xdata()) == [0, 10, 12] and list(training.get_ydata()) == [1.0, 0.5, 0.4]
    assert list(validation.get_ydata()) == [1.1, 0.7, 0.6]
    assert axis.lines[2].get_xdata()[0] == 10  # the line where L-BFGS starts
