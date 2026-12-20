"""The figures of where and how a model is wrong: their numbers by hand, and that each is written."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hybridode.data.dataset import Panel
from hybridode.evaluation.figures import (
    extreme_rows,
    patient_errors,
    plot_calibration,
    plot_error_by_input,
    plot_error_over_time,
    plot_latent_inputs,
    plot_pkpd_parity,
    plot_seed_spread,
    scan_inputs,
)


@pytest.fixture
def panel(small_panel: Panel) -> Panel:
    return small_panel.subset("test")


def test_patient_error_is_the_rms_difference_to_the_truth_at_the_measured_points(panel: Panel) -> None:
    scale = np.full(len(panel.y_names), 2.0)
    prediction = panel.y_clean + 1.0
    np.testing.assert_allclose(patient_errors(panel, prediction, scale), 0.5)
    # a time without measurement does not count: a wrong prediction there changes nothing
    hidden = np.where(panel.mask, prediction, prediction + 100.0)
    np.testing.assert_allclose(patient_errors(panel, hidden, scale), 0.5)


def test_the_extremes_are_the_best_the_median_and_the_worst_patient(panel: Panel) -> None:
    scale = np.ones(len(panel.y_names))
    n = len(panel.x)
    offset = np.arange(n, dtype=float)[:, None, None]
    prediction = panel.y_clean + offset
    best, median, worst = extreme_rows(panel, prediction, scale)
    assert (best, worst) == (0, n - 1) and median == (n - 1) // 2


def test_scans_vary_one_input_and_keep_the_others_at_their_median() -> None:
    train = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]])
    inputs = scan_inputs(train, quantiles=(0.0, 0.5, 1.0))
    assert inputs.shape == (2, 3, 2)
    np.testing.assert_allclose(inputs[0], [[1, 30], [3, 30], [5, 30]])
    np.testing.assert_allclose(inputs[1], [[3, 10], [3, 30], [3, 50]])


def test_calibration_of_the_true_error_model_is_on_the_diagonal(panel: Panel, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    sigma = np.full(panel.y.shape, 0.3)
    noisy = replace(
        panel, y=panel.y_clean + rng.normal(size=panel.y.shape) * sigma, mask=np.ones_like(panel.mask)
    )
    distance = plot_calibration(tmp_path / "calibration.png", noisy, panel.y_clean, sigma, "t")
    assert (tmp_path / "calibration.png").stat().st_size > 0
    assert all(value < 0.05 for value in distance.values())
    # a model which claims a tenth of the noise is far below the diagonal
    narrow = plot_calibration(tmp_path / "narrow.png", noisy, panel.y_clean, sigma / 10, "t")
    assert all(value > 0.3 for value in narrow.values())


def test_the_encoder_which_copies_an_input_is_explained_by_it(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 2))
    z0 = np.column_stack([2 * x[:, 0] + 1, np.zeros(40), rng.normal(size=40)])
    r2 = plot_latent_inputs(tmp_path / "latent.png", z0, x, ("a", "b"), "t")
    assert r2[0] == pytest.approx(1.0) and r2[1] == 0.0 and r2[2] < 0.3


def test_the_figures_are_written(panel: Panel, tmp_path: Path) -> None:
    prediction = panel.y_clean * 1.05
    scale = np.ones(len(panel.y_names))
    plot_error_over_time(tmp_path / "time.png", panel, prediction, "t")
    plot_error_by_input(tmp_path / "input.png", panel, prediction, scale, "t")
    plot_pkpd_parity(tmp_path / "pkpd.png", panel, prediction, "t")
    runs = []
    for k in range(3):
        run = tmp_path / f"run{k}"
        run.mkdir()
        observables = {
            name: {"nrmse_truth": 0.1 * (k + 1), "nrmse_curve": 0.2, "skill_data": 0.9}
            for name in panel.y_names
        }
        (run / "metrics.json").write_text(json.dumps({"test": {"observables": observables}}))
        runs.append(run)
    plot_seed_spread(tmp_path / "seeds.png", runs, "t")
    for name in ("time", "input", "pkpd", "seeds"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
