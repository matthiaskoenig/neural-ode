"""The evaluation of a run: figures, PK/PD measures, information criteria, seeds, and variant A."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib.figure import Figure

from hybridode.cli import main
from hybridode.data.config import ConfigError, DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.data.io import dataset, dataset_path, save_data
from hybridode.evaluation.evaluate import evaluate, find_mechanistic
from hybridode.evaluation.information import fit_error_model, information_criteria, mean_nll, sigma_of
from hybridode.evaluation.pkpd_metrics import auc, negative_share, pkpd_metrics, structure_checks
from hybridode.evaluation.plots import plot_fits, plot_parity, spread_subjects
from hybridode.evaluation.protocol import read_protocol
from hybridode.evaluation.summary import summarize
from hybridode.setup.config import LearningConfig
from hybridode.setup.variants.a_mechanistic import MechanisticModel
from hybridode.tuning.train import train


def test_spread_subjects(small_synthetic: SyntheticData) -> None:
    rows = spread_subjects(small_synthetic, 4)
    assert len(set(rows)) == 4
    doses = small_synthetic.x[rows, 0]
    assert (
        np.all(np.diff(doses) >= 0)
        and doses[0] == small_synthetic.x[:, 0].min()
        and doses[-1] == small_synthetic.x[:, 0].max()
    )
    assert len(spread_subjects(small_synthetic.subset("test"), 100)) == 10


def test_figures(tmp_path: Path, small_synthetic: SyntheticData, drawn: dict[str, Figure]) -> None:
    rows = spread_subjects(small_synthetic, 3)
    dense = np.linspace(small_synthetic.times[0], small_synthetic.times[-1], 20)
    plot_fits(
        tmp_path / "fits.png",
        small_synthetic,
        rows,
        dense,
        np.zeros((3, 20, len(small_synthetic.y_names))),
        "fits",
    )
    plot_parity(tmp_path / "parity.png", small_synthetic, small_synthetic.y, "parity")
    n_obs = len(small_synthetic.y_names)
    # a row for every observable, a column for every patient, with the three lines of a panel
    fits = drawn["fits.png"]
    assert len(fits.axes) == n_obs * len(rows)
    assert [axis.get_ylabel() for axis in fits.axes[:: len(rows)]] == list(small_synthetic.y_names)
    for axis in fits.axes:
        assert len(axis.lines) == 2 and len(axis.collections) == 1
        assert all(np.all(np.isfinite(line.get_ydata())) for line in axis.lines)
    # a panel per observable, a point per patient and time, on the diagonal of the data against itself
    parity = [axis for axis in drawn["parity.png"].axes if axis.get_visible()]
    assert [axis.get_title(loc="left") for axis in parity] == list(small_synthetic.y_names)
    for k, axis in enumerate(parity):
        points = axis.collections[0].get_offsets()
        assert points.shape == (small_synthetic.y[..., k].size, 2)
        np.testing.assert_allclose(points[:, 1], small_synthetic.y[..., k].ravel())


def test_auc_cmax_tmax() -> None:
    times = np.array([0.0, 1.0, 3.0, 4.0])
    np.testing.assert_allclose(auc(times, np.array([0.0, 2.0, 2.0, 0.0])), 1.0 + 4.0 + 1.0)
    np.testing.assert_allclose(auc(times, np.ones((2, 4))), [4.0, 4.0])


def test_pkpd_metrics(small_synthetic: SyntheticData) -> None:
    valid = small_synthetic.subset("valid")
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
    synthetic = SyntheticData(
        times=times,
        x=np.zeros((2, 1)),
        y=np.repeat(truth[None], 2, axis=0),
        y_clean=np.repeat(truth[None], 2, axis=0),
        mask=np.ones((2, 4, 3), dtype=bool),
        split=np.array(["test", "test"]),
        x_names=("dose",),
        y_names=("drug", "amount", "baseline"),
        log_x=(False,),
        n_initial=0,
        u0=np.zeros((2, 0)),
        u0_names=(),
    )
    floors = np.array([0.1, 0.1, 0.1])
    perfect = structure_checks(synthetic.y_clean, synthetic, floors, ("amount",))
    assert perfect["drug"]["before_dose_share"] == 0.0 and np.isnan(perfect["drug"]["decrease_share"])
    assert perfect["amount"]["decrease_share"] == 0.0
    # the baseline is not zero at the dose, so the check does not apply to it
    assert np.isnan(perfect["baseline"]["before_dose_share"])
    prediction = synthetic.y_clean.copy()
    prediction[0, 0, 0] = 0.5  # the drug is there at the time of the dose, in one of two patients
    prediction[1, 2, 1] = 0.5  # the amount falls by 0.5 after 1.0, in the other patient
    prediction[1, 3, 0] = 0.0  # a decrease of the drug is not checked: it is not cumulative
    checks = structure_checks(prediction, synthetic, floors, ("amount",))
    assert checks["drug"]["before_dose_share"] == 0.5 and np.isnan(checks["drug"]["decrease_share"])
    assert checks["amount"]["decrease_share"] == 0.5
    # a fall below the floor is noise
    prediction = synthetic.y_clean.copy()
    prediction[:, 2, 1] -= 0.05
    assert structure_checks(prediction, synthetic, floors, ("amount",))["amount"]["decrease_share"] == 0.0


def test_error_model_and_information_criteria(small_synthetic: SyntheticData) -> None:
    """The error model is recovered from the residuals, and the criteria follow their formulas."""
    rng = np.random.default_rng(0)
    truth = small_synthetic.y_clean
    sigma = 0.02 + 0.1 * np.abs(truth)
    noisy = replace(
        small_synthetic,
        y=truth + sigma * rng.standard_normal(truth.shape),
        mask=np.ones_like(small_synthetic.mask),
    )
    additive, proportional = fit_error_model(truth, noisy)
    np.testing.assert_allclose(additive, 0.02, rtol=0.25)
    np.testing.assert_allclose(proportional, 0.1, rtol=0.15)
    nll = mean_nll(truth, noisy, additive, proportional)
    assert set(nll) == {"all", *small_synthetic.y_names} and np.isfinite(nll["all"])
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


def test_the_three_versions_of_the_information_criteria(small_synthetic: SyntheticData) -> None:
    """AIC_fit is n ln(MSE) plus the penalty, AIC_sd the squared residuals over the known sd plus it."""
    truth = small_synthetic.y_clean
    sd = 0.02 + 0.1 * np.abs(truth)
    rng = np.random.default_rng(1)
    noisy = replace(small_synthetic, y=truth + sd * rng.standard_normal(truth.shape))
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


def test_information_criteria_without_noise(small_synthetic: SyntheticData) -> None:
    """Without noise the standard deviation is zero: AIC_sd and BIC_sd are nan, the others finite."""
    truth = small_synthetic.y_clean
    exact = replace(small_synthetic, y=truth)
    prediction = truth * 1.01
    additive, proportional = fit_error_model(prediction, exact)
    with np.errstate(all="raise"):
        info = information_criteria(prediction, exact, additive, proportional, 50, sd=np.zeros_like(truth))
    assert np.isnan(info["aic_sd"]) and np.isnan(info["bic_sd"])
    assert all(np.isfinite(info[key]) for key in ("aic", "bic", "aic_fit", "bic_fit"))


def _seed_runs(
    small_config: DataConfig, small_learning: LearningConfig, seeds: tuple[int, ...]
) -> list[Path]:
    runs = []
    for seed in seeds:
        learning = replace(small_learning, training=replace(small_learning.training, seed=seed))
        runs.append(train(small_config, learning, variant="b_simple_nn"))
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


def test_the_protocol_is_one_file_for_every_variant(
    small_config: DataConfig, small_learning: LearningConfig, tmp_path: Path
) -> None:
    """Every variant is reported with the measure list of `configs/evaluation.toml`."""
    layer1 = read_protocol().layer1
    assert [measure.key for measure in layer1.measures][:3] == ["fold.gmfe", "fold.afe", "fold.within_1.25"]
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
    other = tmp_path / "evaluation.toml"
    other.write_text(
        read_protocol()
        .text.replace("fold_factors = [1.25, 1.5, 2.0]", "fold_factors = [1.1, 1.5, 3.0]")
        .replace("fold.within_1.25", "fold.within_1.1")
        .replace('fold.within_2"', 'fold.within_3"')
    )
    changed = read_protocol(other)
    assert changed.layer1.fold_factors == (1.1, 1.5, 3.0)
    run = train(small_config, small_learning, variant="b_simple_nn")
    observables = evaluate(run, changed)["observables"]
    assert {"within_1.1", "within_1.5", "within_3"} <= set(observables["C"]["fold"])
    assert "within_2" not in observables["C"]["fold"]
    # the report shows the rows of the changed thresholds, not those of the repository
    report = (run / "report.md").read_text()
    assert "share within 1.1-fold" in report and "share within 3-fold" in report
    assert "share within 1.25-fold" not in report


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('key = "fold.within_2"', 'key = "fold.within_7"', "needs its threshold"),
        ('key = "fold.gmfe"', 'key = "fold.afe"', "twice"),
        ("floor_factor = 3.0", "floor_factor = -1.0", "floor"),
        ("count = 5", "count = 4", "count must be"),
        (
            "values = [1001, 1002, 1003, 1004, 1005]",
            "values = [1001, 1001, 1003, 1004, 1005]",
            "count must be",
        ),
        (
            'skill_references = ["oracle", "mechanistic"]',
            'skill_references = ["oracle", "naive"]',
            "skill_references",
        ),
        ("recovery_fold = 1.5", "recovery_fold = 1.0", "recovery_fold"),
        ("nominal_levels = [0.5, 0.8, 0.9, 0.95]", "nominal_levels = [0.5, 1.2]", "nominal levels"),
    ],
)
def test_the_protocol_is_checked(old: str, new: str, message: str, tmp_path: Path) -> None:
    path = tmp_path / "evaluation.toml"
    path.write_text(read_protocol().text.replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        read_protocol(path)


def test_the_protocol_names_the_missing_key(tmp_path: Path) -> None:
    path = tmp_path / "evaluation.toml"
    path.write_text(read_protocol().text.replace("swap_solver", "swap_solvers", 1))
    with pytest.raises(ConfigError, match="missing"):
        read_protocol(path)
    with pytest.raises(ConfigError, match="does not exist"):
        read_protocol(tmp_path / "none.toml")


def test_the_protocol_has_fresh_seeds_which_are_no_tuning_seeds() -> None:
    """The seeds of the final evaluation are R different ones, away from the small seeds of the data."""
    protocol = read_protocol()
    assert protocol.seeds.count == len(protocol.seeds.values) == 5
    assert min(protocol.seeds.values) >= 1000


def test_summary_needs_evaluated_runs_of_one_configuration(
    small_config: DataConfig, small_learning: LearningConfig
) -> None:
    first, _ = _seed_runs(small_config, small_learning, (1, 2))
    other = train(
        small_config,
        replace(small_learning, name="other", training=replace(small_learning.training, seed=3)),
        variant="b_simple_nn",
    )
    evaluate(other)
    with pytest.raises(ValueError, match="network"):
        summarize([first, other])
    unevaluated = train(
        small_config,
        replace(small_learning, training=replace(small_learning.training, seed=4)),
        variant="b_simple_nn",
    )
    with pytest.raises(ValueError, match="not been evaluated"):
        summarize([first, unevaluated])


#: what every evaluation writes, for every variant
REPORT_FILES = {
    "report.md",
    "metrics.json",
    "metrics.tsv",
    "metrics_observables.tsv",
    "metrics_mappings.tsv",
    "goodness_of_fit.png",
    "bland_altman.png",
    "residual_boxplot.png",
    "curves.png",
    "test_fits.png",
    "curve_parity.png",
    "error_over_time.png",
    "error_by_input.png",
    "calibration.png",
    "pkpd_parity.png",
    "extremes.png",
    "scans.png",
    "interval_calibration.png",
}
#: the measures of layers 1 and 2 which every observable has a value of
MEASURES = (
    "rmse_data",
    "mae_data",
    "rmse_truth",
    "nrmse_truth",
    "r2_truth",
    "nrmse_curve",
    "auc_rel_error",
    "cmax_rel_error",
    "tmax_error",
    "rmse_extrap",
    "nrmse_extrap",
    "nll",
    "coverage_1sd",
)


def _fit_a(small_data: Path, runs: Path) -> Path:
    main(
        [
            "train",
            str(small_data),
            "--variant",
            "a_mechanistic",
            "--fit",
            "--starts",
            "2",
            "--iterations",
            "30",
        ]
    )
    (run,) = (runs / "absorption" / "a_mechanistic").iterdir()
    return run


def test_the_predictor_with_the_generating_values_gives_the_truth(
    small_config: DataConfig, small_synthetic: SyntheticData
) -> None:
    """Nothing fitted: the ODE system with the inputs of the patients is the model which made the data."""
    model = MechanisticModel.create(small_config, small_synthetic, {})
    predict = jax.jit(lambda times, x: model.predict(times, x))
    prediction = np.asarray(predict(jnp.asarray(small_synthetic.times), jnp.asarray(small_synthetic.x)))
    assert prediction.shape == small_synthetic.y_clean.shape
    tolerance = 1e-3 * np.abs(small_synthetic.y_clean).max(axis=(0, 1))
    assert np.all(np.abs(prediction - small_synthetic.y_clean).max(axis=(0, 1)) < tolerance)


def test_a_fitted_parameter_is_no_column(small_config: DataConfig, small_synthetic: SyntheticData) -> None:
    """A fitted parameter is no column of `x`; its estimate changes the prediction."""
    assert "Vplasma" not in small_synthetic.x_names and "CL" not in small_synthetic.x_names
    model = MechanisticModel.create(small_config, small_synthetic, {"Vplasma": 5.0})
    other = MechanisticModel.create(small_config, small_synthetic, {"Vplasma": 10.0})
    times = jnp.asarray(small_synthetic.times)
    x = jnp.asarray(small_synthetic.x[:3])
    assert not np.allclose(model.predict(times, x), other.predict(times, x))
    # an initial value is a column of the patient and changes the prediction
    column = small_synthetic.x_names.index("Agut")
    shifted = np.array(small_synthetic.x[:3])
    shifted[:, column] *= 2.0
    assert not np.allclose(model.predict(times, x), model.predict(times, jnp.asarray(shifted)))


def test_variant_a_is_evaluated_like_the_others(small_data: Path, runs: Path) -> None:
    run = _fit_a(small_data, runs)
    result = evaluate(run)
    assert REPORT_FILES <= {path.name for path in run.iterdir()}
    for name, values in result["observables"].items():
        for key in MEASURES:
            assert np.isfinite(values[key]), (name, key)
        assert np.isfinite(values["fold"]["gmfe"]) and values["fold"]["gmfe"] >= 1.0
        # A is the comparator: there is no skill against itself
        assert "skill_truth_mechanistic" not in values
    record = json.loads((run / "metrics.json").read_text())["evaluation"]
    information = record["information"]
    # k: the fitted parameters and the two parameters of the error model of every observable
    assert information["k"] == 5 + 2 * len(result["observables"])
    assert all(np.isfinite(information[key]) for key in ("aic", "bic", "aic_fit", "bic_fit", "aic_sd"))
    assert record["solver"] is None and record["runtime"]["gradient_seconds_per_batch"] > 0
    text = (run / "report.md").read_text()
    assert "fitted, not trained" in text and "no network" in text
    # the recovery of the generating values and the sources of the intervals, which a run of A states
    found = record["recovery"]
    assert found["e_kappa"] >= 0 and 0 <= found["q"] <= 1 and len(found["parameters"]) == 5
    assert "Recovery of the generating parameters" in text and "recovery rate Q" in text
    assert set(record["uncertainty"]) == {"measurement", "measurement + parameter"}
    pooled = {source: scores["pooled"] for source, scores in record["uncertainty"].items()}
    assert all(np.isfinite(entry["nll"]) and np.isfinite(entry["crps"]) for entry in pooled.values())
    assert pooled["measurement + parameter"]["width"]["0.9"] >= pooled["measurement"]["width"]["0.9"]
    assert "source of the uncertainty: measurement + parameter" in text
    # A is no surrogate of itself
    assert record["surrogate"] is None and "speed_accuracy.png" not in {path.name for path in run.iterdir()}


def test_the_others_are_scored_against_the_fitted_mechanistic_model(
    small_data: Path, small_config: DataConfig, small_learning: LearningConfig, runs: Path
) -> None:
    a_run = _fit_a(small_data, runs)
    run = train(small_config, small_learning, variant="b_simple_nn")
    assert find_mechanistic(small_config, json.loads((run / "run.json").read_text())) == a_run
    result = evaluate(run)["observables"]
    for name, values in result.items():
        assert np.isfinite(values["skill_truth_mechanistic"]), name
        assert values["skill_truth_mechanistic"] == pytest.approx(
            1 - values["rmse_truth"] / values["rmse_truth_mechanistic"]
        )
    assert "skill against the fitted mechanistic model" in (run / "report.md").read_text()
    # the surrogate against the model it approximates: its speed and its physics, with the figures
    surrogate = json.loads((run / "metrics.json").read_text())["evaluation"]["surrogate"]
    assert surrogate["speed"]["speedup"] == pytest.approx(
        surrogate["speed"]["mechanistic_seconds_per_patient"] / surrogate["speed"]["seconds_per_patient"]
    )
    balance = surrogate["mass_balance"]
    assert balance["applicable"] and balance["truth_max_relative"] < 1e-4
    assert 0 <= surrogate["violations"]["share"] <= 1
    assert {"speed_accuracy.png", "interval_calibration.png"} <= {path.name for path in run.iterdir()}
    assert (run / "violations.png").is_file() == (surrogate["violations"]["patients"] > 0)
    text = (run / "report.md").read_text()
    assert (
        "Surrogate against the mechanistic model" in text and "source of the uncertainty: measurement" in text
    )
    # the same fit given by its directory; without a fit there is no such number
    again = evaluate(run, mechanistic=a_run)["observables"]["C"]
    # compared as text: a measure which does not apply is nan, which is not equal to itself
    assert json.dumps(again, sort_keys=True) == json.dumps(result["C"], sort_keys=True)
    shutil.rmtree(a_run)
    assert "skill_truth_mechanistic" not in evaluate(run)["observables"]["C"]


def test_evaluate_on_the_test_patients(run: Path) -> None:
    """The final evaluation adds the test patients to the metrics and writes their figures."""
    first = json.loads((run / "metrics.json").read_text())
    test = evaluate(run)
    assert (test["split"], test["n_subjects"]) == ("test", 10)
    assert all(test["observables"][name]["r2_truth"] > 0.6 for name in ("C", "E"))
    metrics = json.loads((run / "metrics.json").read_text())
    # compared as text, because a measure which does not apply is nan, which is not equal to itself
    assert json.dumps(metrics["test"], sort_keys=True) == json.dumps(test, sort_keys=True)
    assert {part: metrics[part] for part in ("train", "valid", "error_model", "gap")} == first
    # the tables are the format of the mechanistic baseline: a row per part of the split, measured points
    table = (run / "metrics.tsv").read_text(encoding="utf-8").splitlines()
    assert [row.split("\t")[0] for row in table] == ["kind", "training", "validation", "test"]
    assert {"RMSE", "RMSE_w", "GMFE", "AIC", "AIC_sd", "RMSE_truth"} <= set(table[0].split("\t"))
    assert {"aic", "aic_fit", "aic_sd", "bic_sd"} <= set(metrics["evaluation"]["information"])
    assert {
        "test_fits.png",
        "curve_parity.png",
        "goodness_of_fit.png",
        "bland_altman.png",
        "residual_boxplot.png",
        "curves.png",
        "error_over_time.png",
        "error_by_input.png",
        "calibration.png",
        "pkpd_parity.png",
        "extremes.png",
        "scans.png",
        "metrics.tsv",
        "metrics_observables.tsv",
        "metrics_mappings.tsv",
        "report.md",
    } <= {path.name for path in run.iterdir()}


def test_evaluation_report(run: Path, small_config: DataConfig) -> None:
    """The evaluation measures every split in one format and writes a report with the definitions."""
    test = evaluate(run)
    metrics = json.loads((run / "metrics.json").read_text())
    for part in ("train", "valid"):
        assert metrics["evaluation"][part]["split"] == part
    for split in (test, metrics["evaluation"]["train"], metrics["evaluation"]["valid"]):
        for name in ("C", "E"):
            values = split["observables"][name]
            assert {
                "mae_data",
                "fold",
                "coverage_1sd",
                "auc_rel_error",
                "cmax_rel_error",
                "tmax_error",
            } <= set(values)
            assert {"negative_share", "nll", "rmse_data_oracle", "skill_data"} <= set(values)
            assert {"rmse_curve", "r2_curve", "nrmse_curve", "mae_curve"} <= set(values)
            # nothing beats the model which generated the data on the data, up to the noise of the sample
            assert values["skill_data"] < 0.05
    # the normalized error relates to the spread of the population, the same number in every part of the split
    for name in ("C", "E"):
        stds = {
            split["observables"][name]["truth_std"]
            for split in (test, *(metrics["evaluation"][p] for p in ("train", "valid")))
        }
        assert len(stds) == 1
        values = metrics["valid"]["observables"][name]
        assert values["nrmse_truth"] == pytest.approx(values["rmse_truth"] / stds.pop())
    information = metrics["evaluation"]["information"]
    assert information["n_subjects"] == 28 and information["k"] > 100
    assert information["aic"] == pytest.approx(2 * information["k"] - 2 * information["log_likelihood"])
    assert set(information["error_model"]) == set(small_config.observables) and information["floors"]["C"] > 0
    text = (run / "report.md").read_text()
    for part in (
        "## C",
        "## E",
        "## Information criteria",
        "## Definitions",
        "does not hold",
        "## Structure of the prediction",
        "hidden state",
        "Left out on purpose",
        "| train (optimistic) | valid (optimistic) | test |",
    ):
        assert part in text
    assert "optimistic" in text
    parts = (metrics["evaluation"]["train"], metrics["evaluation"]["valid"], test)
    assert [split["optimistic"] for split in parts] == [True, True, False]
    # the checks of the structure apply where they can: the concentration is zero at the dose, and the
    # amount eliminated is cumulative, so only it has the row of the decrease in the report
    for name in ("C", "E"):
        assert {"before_dose_share", "decrease_share"} <= set(test["observables"][name])
    assert 0 <= test["observables"]["C"]["before_dose_share"] <= 1
    assert "share of patients with a prediction above the floor at the dose" in text
    assert "share of patients whose cumulative amount decreases" in text
    assert np.isfinite(test["observables"]["Aelim"]["decrease_share"])
    assert "decrease_share" not in test["observables"]["C"] or np.isnan(
        test["observables"]["C"]["decrease_share"]
    )


def test_training_does_not_touch_the_test_patients(
    small_config: DataConfig, small_learning: LearningConfig
) -> None:
    """The measurements of the test patients are not finite, and still the training and the diagnosis are."""
    synthetic = dataset(small_config)
    test = synthetic.split == "test"
    y, y_clean = synthetic.y.copy(), synthetic.y_clean.copy()
    y[test], y_clean[test] = np.nan, np.nan
    save_data(dataset_path(small_config), replace(synthetic, y=y, y_clean=y_clean))
    run = train(small_config, small_learning, variant="b_simple_nn")
    metrics = json.loads((run / "metrics.json").read_text())
    for part in ("train", "valid"):
        assert np.isfinite(metrics[part]["observables"]["C"]["rmse_truth"])
    assert np.isnan(evaluate(run)["observables"]["C"]["rmse_truth"])
