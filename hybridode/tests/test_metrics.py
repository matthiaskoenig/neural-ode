"""The formulas of the errors, which the tuning and the evaluation share."""

import numpy as np
import pytest

from hybridode.data.dataset import Panel
from hybridode.shared.metrics import coverage, fold_errors, mae, nrmse, panel_metrics, r2, rmse, skill_score


def test_formulas() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0])
    assert rmse(reference, reference) == 0 and r2(reference, reference) == 1
    np.testing.assert_allclose(rmse(reference + 1, reference), 1.0)
    # the mask keeps the values which exist
    np.testing.assert_allclose(rmse(reference + 1, reference, np.array([True, True, False, False])), 1.0)
    # the mean explains nothing
    mean = np.full(4, reference.mean())
    np.testing.assert_allclose([r2(mean, reference), nrmse(mean, reference)], [0.0, 1.0], atol=1e-12)
    # a constant reference has no variance to relate to
    assert np.isnan(r2(reference, np.ones(4))) and np.isnan(nrmse(reference, np.ones(4)))


def test_panel_metrics(small_panel: Panel) -> None:
    valid = small_panel.subset("valid")
    perfect = panel_metrics(valid.y_clean, valid)
    assert (perfect["split"], perfect["n_subjects"]) == ("valid", 10)
    for name, k in (("C", 0), ("E", 1)):
        values = perfect["observables"][name]
        assert values["rmse_truth"] == 0 and values["r2_truth"] == 1
        noise = (valid.y - valid.y_clean)[..., k][valid.mask[..., k]]
        np.testing.assert_allclose(values["rmse_data"], np.sqrt(np.mean(noise**2)), rtol=1e-12)
    # predicting the mean of every observable over the measured points explains nothing there
    means = [valid.y_clean[..., k][valid.mask[..., k]].mean() for k in range(len(valid.y_names))]
    mean = np.broadcast_to(np.asarray(means), valid.y.shape)
    for values in panel_metrics(mean, valid)["observables"].values():
        np.testing.assert_allclose([values["r2_truth"], values["nrmse_truth"]], [0.0, 1.0], atol=1e-12)


def test_the_truth_is_scored_at_the_measured_points_and_the_curve_apart(small_panel: Panel) -> None:
    """A wrong prediction where nothing was measured costs the curve error and not the measured one."""
    valid = small_panel.subset("valid")
    missing = ~valid.mask
    assert missing.any(), "the small panel has missing measurements"
    prediction = valid.y_clean.copy()
    prediction[missing] += 5.0
    for name, k in (("C", 0), ("E", 1)):
        values = panel_metrics(prediction, valid)["observables"][name]
        assert values["rmse_truth"] == 0 and values["mae_truth"] == 0 and values["r2_truth"] == 1
        assert values["rmse_curve"] > 0 and values["r2_curve"] < 1
        np.testing.assert_allclose(
            values["rmse_curve"], np.sqrt(np.mean((prediction[..., k] - valid.y_clean[..., k]) ** 2))
        )
    # a prediction which is exact everywhere has no curve error either
    perfect = panel_metrics(valid.y_clean, valid)["observables"]["C"]
    assert perfect["rmse_curve"] == 0 and perfect["r2_curve"] == 1


def test_panel_metrics_name_the_part_of_the_split(small_panel: Panel) -> None:
    """The result says on which patients it was computed, so a number cannot be mistaken for another."""
    assert (
        panel_metrics(small_panel.y_clean[small_panel.split == "test"], small_panel.subset("test"))["split"]
        == "test"
    )
    with pytest.raises(ValueError, match="one part of the split"):
        panel_metrics(small_panel.y_clean, small_panel)


def test_panel_metrics_mark_the_optimistic_parts(small_panel: Panel) -> None:
    """The training and validation patients took part in the choice of the model: they are optimistic."""
    for part, optimistic in (("train", True), ("valid", True), ("test", False)):
        subset = small_panel.subset(part)
        assert panel_metrics(subset.y_clean, subset)["optimistic"] is optimistic


def test_mae_and_skill() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(mae(reference + np.array([1.0, -1.0, 3.0, 0.0]), reference), 1.25)
    np.testing.assert_allclose(mae(reference + 2, reference, np.array([True, False, False, True])), 2.0)
    # the model which is half as far from the truth as the baseline has a skill of one half
    np.testing.assert_allclose(skill_score(1.0, 2.0), 0.5)
    assert skill_score(3.0, 2.0) < 0 and np.isnan(skill_score(1.0, 0.0))


def test_fold_errors() -> None:
    reference = np.array([1.0, 2.0, 4.0, 0.01, 8.0])
    prediction = np.array([2.0, 1.0, 5.0, 100.0, -3.0])
    mask = np.array([True, True, True, True, False])
    result = fold_errors(prediction, reference, mask, floor=0.5)
    # the point below the floor and the one without measurement do not count
    assert result["n"] == 3
    log_fold = np.log([2.0, 0.5, 1.25])
    np.testing.assert_allclose(result["gmfe"], np.exp(log_fold.mean()))
    np.testing.assert_allclose(result["afe"], np.exp(np.abs(log_fold).mean()))
    np.testing.assert_allclose(result["log_rmse"], np.sqrt(np.mean(log_fold**2)))
    np.testing.assert_allclose(result["nae"], np.mean([1.0, 0.5, 0.25]))
    np.testing.assert_allclose(
        [result["within_1.25"], result["within_1.5"], result["within_2"]], [1 / 3, 1 / 3, 1.0]
    )
    # a prediction which is not positive is raised to the floor: a large error, not an undefined one
    negative = fold_errors(np.array([-1.0]), np.array([4.0]), np.array([True]), floor=0.5)
    np.testing.assert_allclose(negative["gmfe"], 0.5 / 4.0)
    nothing = fold_errors(prediction, reference, np.zeros(5, bool), floor=0.5)
    assert nothing["n"] == 0 and np.isnan(nothing["gmfe"])


def test_coverage() -> None:
    prediction, sigma = np.zeros(6), np.ones(6)
    reference = np.array([0.5, -0.9, 1.5, -2.0, 2.5, 100.0])
    mask = np.array([True, True, True, True, True, False])
    result = coverage(prediction, reference, sigma, mask)
    np.testing.assert_allclose([result["coverage_1sd"], result["coverage_2sd"]], [2 / 5, 4 / 5])


def test_panel_metrics_with_the_optional_measures(small_panel: Panel) -> None:
    valid = small_panel.subset("valid")
    plain = panel_metrics(valid.y_clean, valid)
    assert "fold" not in plain["observables"]["C"] and "coverage_1sd" not in plain["observables"]["C"]
    full = panel_metrics(
        valid.y_clean, valid, floors=np.full(len(valid.y_names), 0.01), sigma=np.full(valid.y.shape, 0.05)
    )
    for name in ("C", "E"):
        values = full["observables"][name]
        assert values["mae_truth"] == 0 and values["fold"]["gmfe"] == pytest.approx(1.0, abs=0.5)
        assert 0 <= values["coverage_1sd"] <= values["coverage_2sd"] <= 1
        assert values["mae_data"] > 0


def test_normalization_by_the_population(small_panel: Panel) -> None:
    """With the spread of the population as the scale, the parts of the split are comparable."""
    reference = np.array([1.0, 2.0, 3.0, 4.0])
    # the scale replaces the standard deviation of the reference: an error of 1 on a scale of 4
    np.testing.assert_allclose(nrmse(reference + 1, reference, scale=4.0), 0.25)
    np.testing.assert_allclose(r2(reference + 1, reference, scale=4.0), 1 - 1 / 16)
    assert np.isnan(nrmse(reference, reference, scale=0.0)) and np.isnan(r2(reference, reference, scale=0.0))
    scale = np.array([0.5, 0.25, 0.4])
    for part in ("train", "valid", "test"):
        data = small_panel.subset(part)
        prediction = data.y_clean + 0.1
        values = panel_metrics(prediction, data, scale=scale)["observables"]
        for k, name in enumerate(("C", "E")):
            # the same error gives the same number in every part of the split
            np.testing.assert_allclose(values[name]["truth_std"], scale[k])
            np.testing.assert_allclose(values[name]["nrmse_truth"], 0.1 / scale[k])
            np.testing.assert_allclose(values[name]["r2_truth"], 1 - (0.1 / scale[k]) ** 2)
