"""The figures of the evaluation."""

from pathlib import Path

import numpy as np

from hybridode.data.dataset import Panel
from hybridode.evaluation.plots import plot_fits, plot_parity, spread_subjects


def test_spread_subjects(small_panel: Panel) -> None:
    rows = spread_subjects(small_panel, 4)
    assert len(set(rows)) == 4
    doses = small_panel.x[rows, 0]
    assert (
        np.all(np.diff(doses) >= 0)
        and doses[0] == small_panel.x[:, 0].min()
        and doses[-1] == small_panel.x[:, 0].max()
    )
    assert len(spread_subjects(small_panel.subset("test"), 100)) == 10


def test_figures(tmp_path: Path, small_panel: Panel) -> None:
    rows = spread_subjects(small_panel, 3)
    dense = np.linspace(small_panel.times[0], small_panel.times[-1], 20)
    plot_fits(tmp_path / "fits.png", small_panel, rows, dense, np.zeros((3, 20, 2)), "fits")
    plot_parity(tmp_path / "parity.png", small_panel, small_panel.y, "parity")
    for name in ("fits.png", "parity.png"):
        assert (tmp_path / name).stat().st_size > 5000
