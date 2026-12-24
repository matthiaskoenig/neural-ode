"""Predictive intervals: the scores at known values, the sources, the draws of the mechanistic model."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.ensemble import evaluate_ensemble
from hybridode.evaluation.information import mean_nll
from hybridode.evaluation.protocol import read_protocol
from hybridode.evaluation.uncertainty import (
    MEASUREMENT,
    MEASUREMENT_PARAMETER,
    crps_gaussian,
    interval_scores,
    parameter_members,
    plot_interval_calibration,
    predictive_sources,
    score_sources,
)
from hybridode.setup.variants.a_mechanistic import MechanisticModel

LEVELS = (0.5, 0.9, 0.95)


@pytest.fixture(scope="module")
def drawn(small_synthetic: SyntheticData) -> tuple[SyntheticData, np.ndarray, np.ndarray]:
    """The test patients with measurements which are exactly Gaussian around a known mean."""
    part = small_synthetic.subset("test")
    rng = np.random.default_rng(0)
    mean = np.abs(part.y_clean) + 1.0
    sd = 0.2 * mean
    y = mean + sd * rng.standard_normal(mean.shape)
    return dataclasses.replace(part, y=y, mask=np.ones_like(part.mask)), mean, sd


def test_the_crps_of_a_gaussian_has_its_closed_form_values() -> None:
    assert crps_gaussian(np.array(0.0), np.array(1.0), np.array(0.0)) == pytest.approx(
        2 * norm.pdf(0) - 1 / np.sqrt(np.pi)
    )
    # it scales with the spread, and is the absolute error where there is none
    assert crps_gaussian(np.array(3.0), np.array(2.0), np.array(3.0)) == pytest.approx(
        2 * crps_gaussian(np.array(0.0), np.array(1.0), np.array(0.0))
    )
    assert crps_gaussian(np.array(1.0), np.array(0.0), np.array(3.5)) == pytest.approx(2.5, rel=1e-6)
    # a proper score: the true spread beats a wrong one on average
    rng = np.random.default_rng(1)
    y = rng.standard_normal(20000)
    scores = {sd: crps_gaussian(np.zeros_like(y), np.full_like(y, sd), y).mean() for sd in (0.3, 1.0, 3.0)}
    assert scores[1.0] < scores[0.3] and scores[1.0] < scores[3.0]


def test_intervals_of_the_true_distribution_are_calibrated_and_have_the_width_of_their_level(
    drawn: tuple[SyntheticData, np.ndarray, np.ndarray],
) -> None:
    part, mean, sd = drawn
    scores = interval_scores(mean, sd, part, LEVELS)
    n = scores["pooled"]["n"]
    assert n == part.mask.sum()
    for level in LEVELS:
        coverage = scores["pooled"]["coverage"][f"{level:g}"]
        assert coverage == pytest.approx(level, abs=4 * np.sqrt(level * (1 - level) / n) + 0.01)
        assert scores["pooled"]["width"][f"{level:g}"] == pytest.approx(
            2 * norm.ppf(0.5 + level / 2) * sd.mean(), rel=1e-9
        )
    # wider intervals cover more and cost width: the pair is reported together
    wide = interval_scores(mean, 3 * sd, part, LEVELS)["pooled"]
    assert wide["coverage"]["0.5"] > scores["pooled"]["coverage"]["0.5"]
    assert wide["width"]["0.5"] == pytest.approx(3 * scores["pooled"]["width"]["0.5"])


def test_the_nll_is_that_of_the_error_model_of_the_run(
    drawn: tuple[SyntheticData, np.ndarray, np.ndarray],
) -> None:
    """The same likelihood as `mean_nll`, so a number of the report and one of the intervals compare."""
    part, mean, _ = drawn
    additive, proportional = np.full(mean.shape[-1], 0.05), np.full(mean.shape[-1], 0.1)
    sources = predictive_sources(mean, None, additive, proportional)
    assert list(sources) == [MEASUREMENT]
    scored = interval_scores(*sources[MEASUREMENT], part, LEVELS)
    expected = mean_nll(mean, part, additive, proportional)
    assert scored["pooled"]["nll"] == pytest.approx(expected["all"])
    for name in part.y_names:
        assert scored["observables"][name]["nll"] == pytest.approx(expected[name])


def test_the_spread_of_the_members_widens_the_intervals_by_its_variance(
    drawn: tuple[SyntheticData, np.ndarray, np.ndarray],
) -> None:
    part, mean, _ = drawn
    additive, proportional = np.full(mean.shape[-1], 0.05), np.zeros(mean.shape[-1])
    spread = np.full(mean.shape, 0.09)
    sources = predictive_sources(mean, spread, additive, proportional)
    assert list(sources) == [MEASUREMENT, MEASUREMENT_PARAMETER]
    np.testing.assert_allclose(sources[MEASUREMENT_PARAMETER][1], np.sqrt(0.05**2 + 0.09))
    scores = score_sources(sources, part, read_protocol())
    assert (
        scores[MEASUREMENT_PARAMETER]["pooled"]["width"]["0.9"]
        > scores[MEASUREMENT]["pooled"]["width"]["0.9"]
    )


def test_the_calibration_figure_has_a_line_for_every_source(
    drawn: tuple[SyntheticData, np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    part, mean, sd = drawn
    sources = {MEASUREMENT: (mean, sd), MEASUREMENT_PARAMETER: (mean, 2 * sd)}
    distance = plot_interval_calibration(tmp_path / "interval_calibration.png", sources, part, "t")
    assert set(distance) == set(sources) and (tmp_path / "interval_calibration.png").stat().st_size > 3000
    assert distance[MEASUREMENT] < distance[MEASUREMENT_PARAMETER]


def test_draws_from_the_fisher_covariance_stay_in_the_bounds_and_are_reproducible(
    small_config: DataConfig, small_synthetic: SyntheticData, tmp_path: Path
) -> None:
    """A parameter which the data do not determine has a large variance: its draws stay in the bounds."""
    names = list(small_config.fit_parameters)
    bounds = small_config.fit_parameters
    estimates = {name: float(np.sqrt(bounds[name].lower * bounds[name].upper)) for name in names}
    model = MechanisticModel.create(small_config, small_synthetic, estimates)
    stage = {
        "names": names,
        "log": [True] * len(names),
        "u": [float(np.log10(estimates[name])) for name in names],
        "covariance": (np.eye(len(names)) * 0.01).tolist(),
    }
    (tmp_path / "fisher_covariance.json").write_text(json.dumps({"PK": stage}))
    test = small_synthetic.subset("test")
    protocol = read_protocol()
    members = parameter_members(tmp_path, small_config, model, small_synthetic, test.x[:3], protocol)
    assert members.shape == (
        protocol.uncertainty.parameter_draws,
        3,
        len(small_synthetic.times),
        len(test.y_names),
    )
    assert np.all(np.isfinite(members)) and members.std(axis=0).max() > 0
    again = parameter_members(tmp_path, small_config, model, small_synthetic, test.x[:3], protocol)
    np.testing.assert_array_equal(members, again)
    # a covariance which makes the draws leave the bounds is clipped, so nothing fails
    huge = {**stage, "covariance": (np.eye(len(names)) * 25.0).tolist()}
    (tmp_path / "fisher_covariance.json").write_text(json.dumps({"PK": huge}))
    clipped = parameter_members(tmp_path, small_config, model, small_synthetic, test.x[:3], protocol)
    assert np.all(np.isfinite(clipped))


def test_an_ensemble_needs_two_runs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least two"):
        evaluate_ensemble([tmp_path])
