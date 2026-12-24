"""The figures of where and how a model is wrong: their numbers by hand, and what each one holds."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.figures import (
    extreme_rows,
    patient_errors,
    plot_calibration,
    plot_error_by_input,
    plot_error_over_time,
    plot_field_check,
    plot_latent_inputs,
    plot_pkpd_parity,
    plot_scans,
    plot_seed_spread,
    scan_inputs,
)
from hybridode.evaluation.plots import plot_fits, plot_parity


@pytest.fixture
def synthetic(small_synthetic: SyntheticData) -> SyntheticData:
    return small_synthetic.subset("test")


def test_patient_error_is_the_rms_difference_to_the_truth_at_the_measured_points(
    synthetic: SyntheticData,
) -> None:
    scale = np.full(len(synthetic.y_names), 2.0)
    prediction = synthetic.y_clean + 1.0
    np.testing.assert_allclose(patient_errors(synthetic, prediction, scale), 0.5)
    # a time without measurement does not count: a wrong prediction there changes nothing
    hidden = np.where(synthetic.mask, prediction, prediction + 100.0)
    np.testing.assert_allclose(patient_errors(synthetic, hidden, scale), 0.5)


def test_the_extremes_are_the_best_the_median_and_the_worst_patient(synthetic: SyntheticData) -> None:
    scale = np.ones(len(synthetic.y_names))
    n = len(synthetic.x)
    offset = np.arange(n, dtype=float)[:, None, None]
    prediction = synthetic.y_clean + offset
    best, median, worst = extreme_rows(synthetic, prediction, scale)
    assert (best, worst) == (0, n - 1) and median == (n - 1) // 2


def test_scans_vary_one_input_and_keep_the_others_at_their_median() -> None:
    train = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]])
    inputs = scan_inputs(train, quantiles=(0.0, 0.5, 1.0))
    assert inputs.shape == (2, 3, 2)
    np.testing.assert_allclose(inputs[0], [[1, 30], [3, 30], [5, 30]])
    np.testing.assert_allclose(inputs[1], [[3, 10], [3, 30], [3, 50]])


def test_calibration_of_the_true_error_model_is_on_the_diagonal(
    synthetic: SyntheticData, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    rng = np.random.default_rng(0)
    sigma = np.full(synthetic.y.shape, 0.3)
    noisy = replace(
        synthetic,
        y=synthetic.y_clean + rng.normal(size=synthetic.y.shape) * sigma,
        mask=np.ones_like(synthetic.mask),
    )
    distance = plot_calibration(tmp_path / "calibration.png", noisy, synthetic.y_clean, sigma, "t")
    assert set(distance) == set(synthetic.y_names)
    assert all(value < 0.05 for value in distance.values())
    # a line for every observable, from a probability to a share, both between zero and one
    (axis,) = drawn["calibration.png"].axes
    lines = [line for line in axis.lines if line.get_label() in synthetic.y_names]
    assert [line.get_label() for line in lines] == list(synthetic.y_names)
    for line in lines:
        probability, share = line.get_xdata(), line.get_ydata()
        assert np.all(np.isfinite(share)) and share.min() >= 0 and share.max() <= 1
        assert np.all(np.diff(probability) > 0)
    # a model which claims a tenth of the noise is far below the diagonal
    narrow = plot_calibration(tmp_path / "narrow.png", noisy, synthetic.y_clean, sigma / 10, "t")
    assert all(value > 0.3 for value in narrow.values())


def test_the_encoder_which_copies_an_input_is_explained_by_it(
    tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 2))
    z0 = np.column_stack([2 * x[:, 0] + 1, np.zeros(40), rng.normal(size=40)])
    r2 = plot_latent_inputs(tmp_path / "latent.png", z0, x, ("a", "b"), "t")
    assert r2[0] == pytest.approx(1.0) and r2[1] == 0.0 and r2[2] < 0.3
    # the cell is the correlation of a component with an input: a row per component, a column per input
    image = drawn["latent.png"].axes[0].images[0].get_array()
    assert image.shape == (3, 2) and image[0, 0] == pytest.approx(1.0) and image[1, 0] == 0.0


def test_the_figures_hold_every_observable(
    synthetic: SyntheticData, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    prediction = synthetic.y_clean * 1.05
    scale = np.ones(len(synthetic.y_names))
    names, n_obs, n_inputs = list(synthetic.y_names), len(synthetic.y_names), len(synthetic.x_names)
    plot_error_over_time(tmp_path / "time.png", synthetic, prediction, "t")
    plot_error_by_input(tmp_path / "input.png", synthetic, prediction, scale, "t")
    plot_pkpd_parity(tmp_path / "pkpd.png", synthetic, prediction, "t")

    # one panel per observable, each with the model and the noise over every sampling time
    visible = [axis for axis in drawn["time.png"].axes if axis.get_visible()]
    assert [axis.get_title(loc="left") for axis in visible] == names
    for axis in visible:
        assert len(axis.lines) == 2 and all(
            len(line.get_xdata()) == len(synthetic.times) for line in axis.lines
        )
        assert all(np.all(np.isfinite(line.get_ydata())) for line in axis.lines)

    # a row per observable, a column per input, a point per patient
    by_input = drawn["input.png"]
    assert len(by_input.axes) == n_obs * n_inputs
    assert [axis.get_xlabel() for axis in by_input.axes[-n_inputs:]] == list(synthetic.x_names)
    assert all(
        axis.get_ylabel().startswith(name)
        for axis, name in zip(by_input.axes[::n_inputs], names, strict=True)
    )
    assert all(axis.collections[0].get_offsets().shape == (len(synthetic.x), 2) for axis in by_input.axes)

    # AUC, Cmax and tmax of every observable, one point per patient
    parity = drawn["pkpd.png"].axes
    assert [axis.get_title(loc="left") for axis in parity] == [
        f"{name}: {measure}" for name in names for measure in ("AUC", "Cmax", "tmax")
    ]
    assert all(len(axis.collections[0].get_offsets()) == len(synthetic.x) for axis in parity)


def test_the_seed_spread_has_a_point_per_run_and_observable(
    synthetic: SyntheticData, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    runs = []
    for k in range(3):
        run = tmp_path / f"run{k}"
        run.mkdir()
        observables = {
            name: {"nrmse_truth": 0.1 * (k + 1), "nrmse_curve": 0.2, "skill_data": 0.9}
            for name in synthetic.y_names
        }
        (run / "metrics.json").write_text(json.dumps({"test": {"observables": observables}}))
        runs.append(run)
    plot_seed_spread(tmp_path / "seeds.png", runs, "t")
    axes = drawn["seeds.png"].axes
    assert len(axes) == 3  # the three measures
    for axis in axes:
        assert [label.get_text() for label in axis.get_xticklabels()] == list(synthetic.y_names)
        assert all(len(points.get_offsets()) == 3 for points in axis.collections)
        assert len(axis.collections) == len(synthetic.y_names)
    # the mean line of the first measure lies at the mean of the three runs
    assert np.allclose(sorted({line.get_ydata()[0] for line in axes[0].lines}), 0.2)


def test_every_figure_shows_all_fifteen_observables(
    many_synthetic: SyntheticData, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    """Apixaban has 15 observables: no figure leaves one out, whatever its layout."""
    synthetic = many_synthetic.subset("test")
    names = list(synthetic.y_names)
    n, n_inputs = len(names), len(synthetic.x_names)
    prediction = synthetic.y_clean * 1.05
    plot_error_over_time(tmp_path / "time.png", synthetic, prediction, "t")
    plot_error_by_input(tmp_path / "input.png", synthetic, prediction, np.ones(n), "t")
    plot_pkpd_parity(tmp_path / "pkpd.png", synthetic, prediction, "t")
    distance = plot_calibration(
        tmp_path / "calibration.png", synthetic, prediction, np.ones(synthetic.y.shape), "t"
    )
    scans = np.zeros((n_inputs, 3, len(synthetic.times), n))
    plot_scans(
        tmp_path / "scans.png",
        synthetic.times,
        scan_inputs(synthetic.x),
        scans,
        scans,
        synthetic.x_names,
        synthetic.y_names,
        "t",
    )
    states = np.ones((20, n))
    plot_field_check(tmp_path / "field.png", states, states, synthetic.y_names, "t")
    rows = np.arange(2)
    plot_fits(tmp_path / "fits.png", synthetic, rows, synthetic.times, synthetic.y_clean[rows], "t")
    plot_parity(tmp_path / "parity.png", synthetic, prediction, "t")

    def titles(name: str) -> list[str]:
        return [axis.get_title(loc="left") for axis in drawn[name].axes if axis.get_visible()]

    assert titles("time.png") == names
    assert [axis.get_ylabel().split("\n")[0] for axis in drawn["input.png"].axes[::n_inputs]] == names
    assert len(drawn["pkpd.png"].axes) == 3 * n
    assert set(distance) == set(names)
    assert [line.get_label() for line in drawn["calibration.png"].axes[0].lines[1:]] == names
    # more observables than colours: no two lines look the same
    looks = {(line.get_color(), line.get_linestyle()) for line in drawn["calibration.png"].axes[0].lines[1:]}
    assert len(looks) == n
    assert [axis.get_ylabel() for axis in drawn["scans.png"].axes[::n_inputs]] == names
    assert titles("field.png") == names
    assert [axis.get_ylabel() for axis in drawn["fits.png"].axes[:: len(rows)]] == names
    assert titles("parity.png") == names


def test_a_vector_of_fifty_six_observables_is_drawn_whole_on_pages(
    full_synthetic: SyntheticData, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    """No figure cuts the output vector: the observables go to pages of at most 20, none is left out."""
    synthetic = full_synthetic.subset("test")
    names, n, n_inputs = list(synthetic.y_names), len(synthetic.y_names), len(synthetic.x_names)
    prediction = synthetic.y_clean * 1.05
    plot_error_over_time(tmp_path / "time.png", synthetic, prediction, "t")
    plot_error_by_input(tmp_path / "input.png", synthetic, prediction, np.ones(n), "t")
    plot_pkpd_parity(tmp_path / "pkpd.png", synthetic, prediction, "t")
    states = np.ones((20, n))
    plot_field_check(tmp_path / "field.png", states, states, synthetic.y_names, "t")
    rows = np.arange(2)
    plot_fits(tmp_path / "fits.png", synthetic, rows, synthetic.times, synthetic.y_clean[rows], "t")
    plot_parity(tmp_path / "parity.png", synthetic, prediction, "t")
    scans = np.zeros((n_inputs, 3, len(synthetic.times), n))
    plot_scans(
        tmp_path / "scans.png",
        synthetic.times,
        scan_inputs(synthetic.x),
        scans,
        scans,
        synthetic.x_names,
        names,
        "t",
    )

    def pages_of(stem: str) -> list[Figure]:
        found = [drawn[f"{stem}.png"]] + [drawn[f"{stem}-{k:02d}.png"] for k in (2, 3)]
        assert f"{stem}-04.png" not in drawn
        return found

    def titles(figure: Figure) -> list[str]:
        return [axis.get_title(loc="left") for axis in figure.axes if axis.get_visible()]

    assert sum(len(titles(figure)) for figure in pages_of("time")) == n
    assert [t for figure in pages_of("time") for t in titles(figure)] == names
    assert [t for figure in pages_of("field") for t in titles(figure)] == names
    assert [t for figure in pages_of("parity") for t in titles(figure)] == names
    for stem, per_observable in (("input", n_inputs), ("pkpd", 3), ("scans", n_inputs), ("fits", len(rows))):
        assert sum(len(figure.axes) for figure in pages_of(stem)) == per_observable * n
        # a page has at most 20 rows of panels, so every panel stays readable
        assert all(len(figure.axes) <= 20 * per_observable for figure in pages_of(stem))
