"""The learning curve of the diagnosis."""

from pathlib import Path

from hybridode.tuning.diagnostics import plot_learning


def test_learning_curve(tmp_path: Path) -> None:
    log = [
        {"step": 0, "phase": "adam", "train": 1.0, "valid": 1.1},
        {"step": 10, "phase": "adam", "train": 0.5, "valid": 0.7},
        {"step": 12, "phase": "lbfgs", "train": 0.4, "valid": 0.6},
    ]
    plot_learning(tmp_path / "learning.png", log, "learning")
    assert (tmp_path / "learning.png").stat().st_size > 5000
