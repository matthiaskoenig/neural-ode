"""The figures, the PK/PD measures, the information criteria and the summary over seeds of the evaluation."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.data.config import ConfigError, DataConfig
from hybridode.data.dataset import Panel
from hybridode.evaluation.evaluate import evaluate
from hybridode.evaluation.information import fit_error_model, information_criteria, mean_nll, sigma_of
from hybridode.evaluation.layer1 import read_layer1
from hybridode.evaluation.pkpd_metrics import auc, negative_share, pkpd_metrics, structure_checks
from hybridode.evaluation.plots import plot_fits, plot_parity, spread_subjects
from hybridode.evaluation.summary import summarize
from hybridode.setup.config import LearningConfig
from hybridode.tuning.train import train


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


def test_figures(tmp_path: Path, small_panel: Panel, drawn: dict[str, Figure]) -> None:
    rows = spread_subjects(small_panel, 3)
    dense = np.linspace(small_panel.times[0], small_panel.times[-1], 20)
    plot_fits(
        tmp_path / "fits.png", small_panel, rows, dense, np.zeros((3, 20, len(small_panel.y_names))), "fits"
    )
    plot_parity(tmp_path / "parity.png", small_panel, small_panel.y, "parity")
    n_obs = len(small_panel.y_names)
    # a row for every observable, a column for every patient, with the three lines of a panel
    fits = drawn["fits.png"]
    assert len(fits.axes) == n_obs * len(rows)
    assert [axis.get_ylabel() for axis in fits.axes[:: len(rows)]] == list(small_panel.y_names)
    for axis in fits.axes:
        assert len(axis.lines) == 2 and len(axis.collections) == 1
        assert all(np.all(np.isfinite(line.get_ydata())) for line in axis.lines)
    # a panel per observable, a point per patient and time, on the diagonal of the data against itself
    parity = [axis for axis in drawn["parity.png"].axes if axis.get_visible()]
    assert [axis.get_title(loc="left") for axis in parity] == list(small_panel.y_names)
    for k, axis in enumerate(parity):
        points = axis.collections[0].get_offsets()
        assert points.shape == (small_panel.y[..., k].size, 2)
        np.testing.assert_allclose(points[:, 1], small_panel.y[..., k].ravel())


def test_auc_cmax_tmax() -> None:
    times = np.array([0.0, 1.0, 3.0, 4.0])
    np.testing.assert_allclose(auc(times, np.array([0.0, 2.0, 2.0, 0.0])), 1.0 + 4.0 + 1.0)
    np.testing.assert_allclose(auc(times, np.ones((2, 4))), [4.0, 4.0])


def test_pkpd_metrics(small_panel: Panel) -> None:
    valid = small_panel.subset("valid")
    perfect = pkpd_metrics(valid.y_clean, valid)
    for errors in perfect.values():
        assert errors == {"auc_rel_error": 0.0, "cmax_rel_error": 0.0, "tmax_error": 0.0}
    # a prediction which is 10 percent too high everywhere
    high = pkpd_metrics(1.1 * valid.y_clean, valid)
    for errors in high.values():
        np.testing.assert_allclose([errors["auc_rel_error"], errors["cmax_rel_error"]], 0.1, rtol=1e-9)
        assert errors["tmax_error"] == 0.0
    # a curve which peaks at another time: tmax is a difference in time, not a ratio
    flat = np.zeros_like(valid.y_clean)
    flat[..., 0] = 1.0
    assert pkpd_metrics(flat, valid)["C"]["tmax_error"] > 0
    assert np.all([0 <= v <= 1 for v in negative_share(valid.y_clean, valid).values()])
    assert negative_share(-np.ones_like(valid.y_clean), valid) == dict.fromkeys(valid.y_names, 1.0)


def test_structure_checks() -> None:
    """Counts of what nothing forbids a surrogate: a substance at the dose, a falling cumulative amount."""
    times = np.array([0.0, 1.0, 2.0, 3.0])
    # drug: zero at the dose; amount: accumulates; baseline: not zero at the dose
    truth = np.stack(
        [np.array([0.0, 1.0, 2.0, 1.0]), np.array([0.0, 1.0, 2.0, 3.0]), np.full(4, 5.0)], axis=-1
    )
    panel = Panel(
        times=times,
        x=np.zeros((2, 1)),
        y=np.repeat(truth[None], 2, axis=0),
        y_clean=np.repeat(truth[None], 2, axis=0),
        mask=np.ones((2, 4, 3), dtype=bool),
        split=np.array(["test", "test"]),
        x_names=("dose",),
        y_names=("drug", "amount", "baseline"),
        log_x=(False,),
    )
    floors = np.array([0.1, 0.1, 0.1])
    perfect = structure_checks(panel.y_clean, panel, floors, ("amount",))
    assert perfect["drug"]["before_dose_share"] == 0.0 and np.isnan(perfect["drug"]["decrease_share"])
    assert perfect["amount"]["decrease_share"] == 0.0
    # the baseline is not zero at the dose, so the check does not apply to it
    assert np.isnan(perfect["baseline"]["before_dose_share"])
    prediction = panel.y_clean.copy()
    prediction[0, 0, 0] = 0.5  # the drug is there at the time of the dose, in one of two patients
    prediction[1, 2, 1] = 0.5  # the amount falls by 0.5 after 1.0, in the other patient
    prediction[1, 3, 0] = 0.0  # a decrease of the drug is not checked: it is not cumulative
    checks = structure_checks(prediction, panel, floors, ("amount",))
    assert checks["drug"]["before_dose_share"] == 0.5 and np.isnan(checks["drug"]["decrease_share"])
    assert checks["amount"]["decrease_share"] == 0.5
    # a fall below the floor is noise
    prediction = panel.y_clean.copy()
    prediction[:, 2, 1] -= 0.05
    assert structure_checks(prediction, panel, floors, ("amount",))["amount"]["decrease_share"] == 0.0


def test_error_model_and_information_criteria(small_panel: Panel) -> None:
    """The error model is recovered from the residuals, and the criteria follow their formulas."""
    rng = np.random.default_rng(0)
    truth = small_panel.y_clean
    sigma = 0.02 + 0.1 * np.abs(truth)
    noisy = replace(
        small_panel, y=truth + sigma * rng.standard_normal(truth.shape), mask=np.ones_like(small_panel.mask)
    )
    additive, proportional = fit_error_model(truth, noisy)
    np.testing.assert_allclose(additive, 0.02, rtol=0.25)
    np.testing.assert_allclose(proportional, 0.1, rtol=0.15)
    nll = mean_nll(truth, noisy, additive, proportional)
    assert set(nll) == {"all", *small_panel.y_names} and np.isfinite(nll["all"])
    info = information_criteria(truth, noisy, additive, proportional, n_weights=100)
    assert (info["k"], info["n_fit"], info["n_subjects"]) == (
        100 + 2 * truth.shape[-1],
        truth.size,
        len(truth),
    )
    np.testing.assert_allclose(info["log_likelihood"], -nll["all"] * truth.size, rtol=1e-9)
    np.testing.assert_allclose(info["aic"], 2 * info["k"] - 2 * info["log_likelihood"])
    np.testing.assert_allclose(info["bic"], info["k"] * np.log(truth.size) - 2 * info["log_likelihood"])
    np.testing.assert_allclose(sigma_of(np.array([-2.0]), np.array([0.1]), np.array([0.5])), 1.1)
    # a worse prediction has a lower likelihood under the same error model
    worse = information_criteria(truth * 1.5, noisy, additive, proportional, 100)
    assert worse["aic"] > info["aic"]


def test_the_three_versions_of_the_information_criteria(small_panel: Panel) -> None:
    """AIC_fit is n ln(MSE) plus the penalty, AIC_sd the squared residuals over the known sd plus it."""
    truth = small_panel.y_clean
    sd = 0.02 + 0.1 * np.abs(truth)
    rng = np.random.default_rng(1)
    noisy = replace(small_panel, y=truth + sd * rng.standard_normal(truth.shape))
    additive, proportional = fit_error_model(truth, noisy)
    info = information_criteria(truth, noisy, additive, proportional, n_weights=50, sd=sd)
    mask = noisy.mask
    n, residual = int(mask.sum()), (noisy.y - truth)[mask]
    np.testing.assert_allclose(info["aic_fit"], n * np.log(np.mean(residual**2)) + 100)
    np.testing.assert_allclose(info["bic_fit"], n * np.log(np.mean(residual**2)) + 50 * np.log(n))
    chi2 = float(np.sum((residual / sd[mask]) ** 2))
    np.testing.assert_allclose(info["aic_sd"], chi2 + 100)
    np.testing.assert_allclose(info["bic_sd"], chi2 + 50 * np.log(n))
    # for the true error model the squared residuals over the sd are about one per measurement
    assert chi2 / n == pytest.approx(1.0, rel=0.1)
    assert "aic_sd" not in information_criteria(truth, noisy, additive, proportional, 50)


def _seed_runs(
    small_config: DataConfig, small_learning: LearningConfig, seeds: tuple[int, ...]
) -> list[Path]:
    runs = []
    for seed in seeds:
        learning = replace(small_learning, training=replace(small_learning.training, seed=seed))
        runs.append(train(small_config, learning))
        evaluate(runs[-1])
    return runs


def test_summary_over_seeds(small_config: DataConfig, small_learning: LearningConfig) -> None:
    """The final numbers are the mean and the spread over runs with fresh seeds, on the test patients."""
    runs = _seed_runs(small_config, small_learning, (100, 101, 102))
    result = summarize(runs)
    assert result["seeds"] == [100, 101, 102] and result["runs"] == 3 and result["n_subjects"] == 10
    rmse = result["observables"]["C"]["rmse_truth"]
    values = [
        json.loads((run / "metrics.json").read_text())["test"]["observables"]["C"]["rmse_truth"]
        for run in runs
    ]
    np.testing.assert_allclose(
        [rmse["mean"], rmse["std"], rmse["min"], rmse["max"]],
        [np.mean(values), np.std(values, ddof=1), min(values), max(values)],
    )
    assert rmse["std"] > 0 and "fold.gmfe" in result["observables"]["E"]
    # the numbers which `evaluate` added next to the test measures, by their path
    for path in ("train.observables.C.rmse_data", "valid.observables.E.nrmse_truth", "information.aic"):
        assert result["evaluation"][path]["std"] > 0, path
    assert "runtime.gradient_seconds_per_batch" in result["evaluation"]
    with pytest.raises(ValueError, match="at least two"):
        summarize(runs[:1])
    with pytest.raises(ValueError, match="twice"):
        summarize([runs[0], runs[0]])


def test_layer1_is_one_file_for_every_variant(
    small_config: DataConfig, small_learning: LearningConfig, tmp_path: Path
) -> None:
    """Every variant is reported with the measure list of `configs/evaluation/layer1.toml`."""
    layer1 = read_layer1()
    assert [measure.key for measure in layer1.measures][:3] == ["rmse_data", "mae_data", "fold.gmfe"]
    keys = {}
    for variant in ("b_simple_nn", "d_neural_ode"):
        seeds = [
            train(
                small_config,
                replace(small_learning, training=replace(small_learning.training, seed=s)),
                variant=variant,
            )
            for s in (1, 2)
        ]
        for run in seeds:
            evaluate(run)
        summary = summarize(seeds)
        keys[variant] = {name: set(measures) for name, measures in summary["observables"].items()}
        for name, measures in summary["observables"].items():
            for measure in (*layer1.measures, *layer1.checks):
                assert measure.key in measures, (variant, name, measure.key)
    assert keys["b_simple_nn"] == keys["d_neural_ode"]
    # the thresholds of the computation are those of the file: a changed file changes the measures
    other = tmp_path / "layer1.toml"
    other.write_text(
        layer1.text.replace("thresholds = [1.25, 1.5, 2.0]", "thresholds = [1.1, 1.5, 3.0]")
        .replace("fold.within_1.25", "fold.within_1.1")
        .replace('fold.within_2"', 'fold.within_3"')
    )
    changed = read_layer1(other)
    assert changed.folds == (1.1, 1.5, 3.0)
    run = train(small_config, small_learning)
    observables = evaluate(run, changed)["observables"]
    assert {"within_1.1", "within_1.5", "within_3"} <= set(observables["C"]["fold"])
    assert "within_2" not in observables["C"]["fold"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('key = "fold.within_2"', 'key = "fold.within_7"', "needs its threshold"),
        ('key = "rmse_data"', 'key = "mae_data"', "twice"),
        ("factor = 3.0", "factor = -1.0", "floor"),
    ],
)
def test_layer1_is_checked(old: str, new: str, message: str, tmp_path: Path) -> None:
    path = tmp_path / "layer1.toml"
    path.write_text(read_layer1().text.replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        read_layer1(path)


def test_summary_needs_evaluated_runs_of_one_configuration(
    small_config: DataConfig, small_learning: LearningConfig
) -> None:
    first, _ = _seed_runs(small_config, small_learning, (1, 2))
    other = train(
        small_config, replace(small_learning, name="other", training=replace(small_learning.training, seed=3))
    )
    evaluate(other)
    with pytest.raises(ValueError, match="network"):
        summarize([first, other])
    unevaluated = train(
        small_config, replace(small_learning, training=replace(small_learning.training, seed=4))
    )
    with pytest.raises(ValueError, match="not been evaluated"):
        summarize([first, unevaluated])
