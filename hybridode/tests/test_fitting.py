"""The fit of variant A: objective, multistart, profiles, Fisher information, recovery and the run."""

import dataclasses
import itertools
import json
import re
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from sbml2jax.model import SolverSettings

from hybridode.cli import main
from hybridode.data.config import DataConfig, FitParameter, read_data_config
from hybridode.data.dataset import generate_data
from hybridode.data.fitdata import from_synthetic
from hybridode.data.simulate import mechanistic_model
from hybridode.evaluation.fit_metrics import fit_tables
from hybridode.evaluation.fit_plots import (
    plot_bland_altman,
    plot_curve_grid,
    plot_each_mapping,
    plot_goodness_of_fit,
    plot_residual_boxplot,
    select_runs,
)
from hybridode.evaluation.protocol import default_protocol
from hybridode.evaluation.recovery import recovery
from hybridode.setup.io.load import load
from hybridode.setup.io.runs import COVARIANCE_FILE
from hybridode.setup.variants.a_mechanistic import Predictor, _groups, solver_settings
from hybridode.tuning.fitting.identifiability import (
    Profile,
    classify,
    fisher_table,
    profile,
    profile_table,
    recovery_table,
    threshold,
    write_table,
)
from hybridode.tuning.fitting.objective import Objective
from hybridode.tuning.fitting.optimize import fit, starting_points
from hybridode.tuning.fitting.plots import (
    plot_cost_bar,
    plot_each_profile,
    plot_profiles,
    plot_recovery,
    plot_traces,
    plot_waterfall,
)
from hybridode.tuning.fitting.recovery import (
    recovery_material,
    reference_values,
    write_covariance,
)

KINDS = {"train": "training", "valid": "validation"}


@pytest.fixture(scope="module")
def fixed_config(small_data: Path, tmp_path_factory: pytest.TempPathFactory) -> DataConfig:
    """The small data with three fitted parameters: `ka` and `CL` stay at their value in the model."""
    text = small_data.read_text()
    for name in ("ka", "CL"):
        text, count = re.subn(rf"^\[parameters\.{name}\].*?(?=^\[)", "", text, flags=re.MULTILINE | re.DOTALL)
        assert count == 1, name
    path = tmp_path_factory.mktemp("fixed") / "absorption.toml"
    path.write_text(text)
    return read_data_config(path)


@pytest.fixture(scope="module")
def setup(fixed_config: DataConfig):
    synthetic = generate_data(fixed_config)
    data = from_synthetic(synthetic, fixed_config, kinds=KINDS)
    model = mechanistic_model(fixed_config)
    settings = SolverSettings(rtol=fixed_config.rtol, atol=fixed_config.atol)
    return data, model, settings, fixed_config


@pytest.fixture(scope="module")
def objective(setup) -> Objective:
    data, model, settings, config = setup
    return Objective(model, data, settings, config.fit_parameters)


@pytest.fixture(scope="module")
def predictor(setup, objective) -> Predictor:
    data, model, settings, _ = setup
    return Predictor(model, data, settings, objective.names)


def test_the_mechanistic_model_solves_with_the_numerics_of_the_data_file(small_config: DataConfig) -> None:
    """A and the networks of D and E read one `[numerics]`: the settings of A are those of the data file."""
    settings = solver_settings(small_config.numerics)
    assert (settings.rtol, settings.atol, settings.max_steps) == small_config.numerics.solver
    assert small_config.numerics.solver == (1e-4, 1e-6, 4096)


def test_prediction_at_the_generating_parameters_is_the_simulation_of_the_data(setup, predictor) -> None:
    data = setup[0]
    prediction = np.asarray(predictor(predictor.model.p[predictor._index]))
    assert prediction.shape == (len(data),)
    np.testing.assert_allclose(prediction, data.truth, rtol=1e-5, atol=1e-8)


def test_prediction_changes_with_a_fitted_parameter_and_is_differentiable(setup, predictor) -> None:
    data = setup[0]
    theta = np.asarray(predictor.model.p)[predictor._index]
    names = predictor.parameters
    changed = theta.copy()
    changed[names.index("Vplasma")] *= 2.0
    prediction = np.asarray(predictor(changed))
    # the concentration of the first sample after the dose is the amount over the volume, so it halves
    first = (data.point_observable == data.observables.index("C")) & (data.time == data.time.min())
    assert not np.allclose(prediction, data.truth)
    assert np.all(np.asarray(predictor(theta))[first] >= prediction[first])
    gradient = jax.grad(lambda t: predictor(t).sum())(jax.numpy.asarray(theta))
    assert np.all(np.isfinite(gradient)) and np.all(gradient != 0)


def test_only_inputs_of_the_model_can_be_fitted(setup) -> None:
    data, model, settings, _ = setup
    with pytest.raises(ValueError, match="not_an_input"):
        Predictor(model, data, settings, ("not_an_input",))


def test_objective_is_lower_at_the_truth_and_has_a_gradient(objective) -> None:
    truth = objective.to_u(objective.current())
    start = objective.to_u(np.array([p.start for p in objective.parameters.values()]))
    assert float(objective.cost(truth)) < float(objective.cost(start))
    cost, gradient = objective.value_and_grad(start)
    assert np.isfinite(cost) and gradient.shape == (3,) and np.any(gradient != 0)


def test_objective_counts_the_training_curves_only(setup, objective) -> None:
    data, model, settings, config = setup
    assert not objective.data.kind_points("validation").any()
    assert len(objective.data) == int(data.kind_points("training").sum()) < len(data)
    with pytest.raises(ValueError, match="no curve is of the kinds"):
        Objective(model, data, settings, config.fit_parameters, kinds=("outlier",))


def test_parameters_are_searched_on_their_logarithm(objective) -> None:
    theta = np.array([5.0, 1.0, 0.5])
    np.testing.assert_allclose(objective.to_u(theta), np.log10(theta))
    np.testing.assert_allclose(np.asarray(objective.to_theta(objective.to_u(theta))), theta)
    linear = Objective(
        objective.model,
        objective.data,
        objective.settings,
        {"Emax": FitParameter(lower=0.0, upper=5.0, log=False)},
        kinds=objective.data.kinds,
    )
    assert linear.to_u(np.array([2.0]))[0] == 2.0 and linear.lower[0] == 0.0


def test_the_first_start_is_the_configured_one_and_the_rest_are_random(objective) -> None:
    points = starting_points(objective, 4, seed=3)
    configured = np.array([p.start for p in objective.parameters.values()])
    np.testing.assert_allclose(points[0], objective.to_u(configured))
    assert np.all(points >= objective.lower) and np.all(points <= objective.upper)
    np.testing.assert_array_equal(points, starting_points(objective, 4, seed=3))
    assert not np.allclose(points[1], points[2])


@pytest.fixture(scope="module")
def fitted(objective):
    return fit(objective, n_starts=2, seed=1, max_iterations=60)


def test_multistart_recovers_the_parameters_of_the_data(objective, fitted) -> None:
    truth = objective.current()
    np.testing.assert_allclose(fitted.best.theta, truth, rtol=0.25)
    assert len(fitted.runs) == 2 and all(len(run.trace) > 0 for run in fitted.runs)
    assert fitted.runs[0].cost == pytest.approx(fitted.runs[1].cost, rel=1e-2)
    trace = fitted.best.trace
    assert all(b <= a + 1e-9 for a, b in itertools.pairwise(trace))


def test_fit_result_is_written_like_the_report_of_the_fit(fitted, tmp_path: Path) -> None:
    fitted.write(tmp_path / "optimization_result.tsv")
    lines = (tmp_path / "optimization_result.tsv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    assert header[0] == "run" and len(lines) == 3
    assert any("Vplasma" in column for column in header)


def test_profile_rises_on_both_sides_of_an_identified_parameter(objective, fitted) -> None:
    best = fitted.best.theta
    prof = profile(objective, best, index=1, n_points=7)
    assert prof.name == "Emax" and np.all(np.diff(prof.values) > 0)
    assert prof.optimum[1] <= float(np.min(prof.costs)) + 1e-6
    verdict = classify(prof, log=True)
    assert verdict["identifiability"] == "identifiable"
    assert verdict["ci_lower"] < best[1] < verdict["ci_upper"]


def test_the_profile_of_the_only_parameter_of_a_stage_is_its_cost_curve(setup) -> None:
    """A stage with one parameter has nothing to adjust at a fixed value: the profile is the cost itself."""
    data, model, settings, config = setup
    single = Objective(model, data, settings, {"Vplasma": config.fit_parameters["Vplasma"]})
    best = np.asarray([single.current()[0]])
    prof = profile(single, best, index=0, n_points=4)
    assert prof.name == "Vplasma" and len(prof.values) >= 3 and np.all(np.diff(prof.values) > 0)
    for value, cost in zip(prof.values, prof.costs, strict=True):
        np.testing.assert_allclose(cost, float(single.cost(single.to_u(np.asarray([value])))), rtol=1e-9)
    # the cost is smallest at the value of the data
    assert prof.optimum[1] <= float(np.min(prof.costs)) + 1e-9


def test_classification_of_profiles_by_hand() -> None:
    level = threshold()
    assert level == pytest.approx(1.92, abs=0.01)
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    def verdict(costs: list[float]) -> dict:
        return classify(Profile("p", values, np.array(costs), (3.0, costs[2]), True), log=False)

    both = verdict([6.0, 1.0, 0.0, 1.0, 6.0])
    assert both["identifiability"] == "identifiable"
    # the cost crosses the level between the two outer values, by linear interpolation
    assert both["ci_lower"] == pytest.approx(1.0 + (6.0 - level) / (6.0 - 1.0))
    assert both["ci_upper"] == pytest.approx(5.0 - (6.0 - level) / (6.0 - 1.0))
    assert verdict([1.0, 0.5, 0.0, 3.0, 6.0])["identifiability"] == "non_identifiable_lower"
    assert verdict([6.0, 3.0, 0.0, 0.5, 1.0])["identifiability"] == "non_identifiable_upper"
    assert verdict([1.0, 0.5, 0.0, 0.5, 1.0])["identifiability"] == "non_identifiable"
    flat = verdict([0.01, 0.005, 0.0, 0.005, 0.01])
    assert flat["identifiability"] == "structurally_non_identifiable"
    assert flat["ci_lower"] is None and flat["ci_upper"] is None


def test_fisher_information_gives_the_standard_error_on_the_log_scale(objective, fitted) -> None:
    rows = fisher_table(objective, fitted.best.theta)
    assert [r["parameter"] for r in rows] == ["Vplasma", "Emax", "EC50"]
    for row in rows:
        assert row["se"] > 0 and np.isfinite(row["cv"])
        assert row["cv"] == pytest.approx(row["se"] * np.log(10) * 100)
        assert row["ci_lower"] < row["value"] < row["ci_upper"]
        assert row["ci_upper"] / row["value"] == pytest.approx(row["value"] / row["ci_lower"])


def test_recovery_table_compares_the_estimate_with_the_truth(objective, fitted) -> None:
    truth = objective.current()
    rows = recovery_table(objective, fitted.best.theta, truth, fisher_table(objective, fitted.best.theta))
    assert [r["truth"] for r in rows] == pytest.approx(list(truth))
    for row in rows:
        assert row["error"] == pytest.approx(np.log(row["estimate"]) - np.log(row["truth"]))
        assert abs(row["error"]) < 0.3


def _stage(objective, result) -> SimpleNamespace:
    return SimpleNamespace(
        stage=SimpleNamespace(name="PK"), objective=objective, result=result, best=result.best.theta
    )


def test_recovery_counts_the_starts_within_a_fold_of_the_generating_values(objective, fitted) -> None:
    truth = objective.current()
    reference = dict(zip(objective.names, truth, strict=True))
    found = recovery(recovery_material([_stage(objective, fitted)], reference), 1.5)
    errors = np.log(fitted.best.theta) - np.log(truth)
    assert found["e_kappa"] == pytest.approx(float(np.sum(errors**2)))
    thetas = np.asarray([run.theta for run in fitted.runs])
    expected = np.mean(np.all(np.abs(np.log(thetas / truth)) <= np.log(1.5), axis=1))
    assert found["q"] == pytest.approx(expected) and found["starts"] == len(fitted.runs)
    assert found["q_by_stage"] == {"PK": pytest.approx(expected)}
    assert found["q"] == 1.0
    # a fold which no estimate meets is not recovered, a looser one is
    assert recovery(recovery_material([_stage(objective, fitted)], reference), 1.0 + 1e-12)["q"] == 0.0
    assert 0.0 <= found["ci_coverage"] <= 1.0 and len(found["parameters"]) == len(objective.names)


def test_the_reference_of_a_fitted_parameter_is_its_value_in_the_model(setup) -> None:
    _, model, _, config = setup
    values = reference_values(config, model)
    assert set(values) == set(config.fit_parameters)
    for name, value in values.items():
        assert value == pytest.approx(float(model.p[model.module.INPUTS.index(name)]))


def test_the_covariance_of_every_stage_is_written(objective, fitted, tmp_path: Path) -> None:
    write_covariance(tmp_path / COVARIANCE_FILE, [_stage(objective, fitted)])
    content = json.loads((tmp_path / COVARIANCE_FILE).read_text())
    stage = content["PK"]
    covariance = np.asarray(stage["covariance"])
    assert stage["names"] == list(objective.names) and covariance.shape == (3, 3)
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-9 * np.abs(covariance).max())
    assert np.all(np.diag(covariance) >= 0)
    assert stage["log"] == [True, True, True] and len(stage["u"]) == 3


def test_tables_are_written(objective, fitted, tmp_path: Path) -> None:
    best = fitted.best.theta
    profiles = [profile(objective, best, k, n_points=3) for k in range(3)]
    rows = profile_table(objective, best, profiles, {"Vplasma": "l"})
    assert [r["parameter"] for r in rows] == ["Vplasma", "Emax", "EC50"] and rows[0]["unit"] == "l"
    write_table(tmp_path / "identifiability.tsv", rows)
    header = (tmp_path / "identifiability.tsv").read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert header[:3] == ["parameter", "value", "unit"]


def test_figures_are_written(setup, objective, predictor, fitted, tmp_path: Path, drawn) -> None:
    data = setup[0]
    best = fitted.best.theta
    prediction = np.asarray(predictor(best))
    tables = fit_tables(data, prediction, n_parameters=3)
    plot_goodness_of_fit(tmp_path / "gof.png", data, prediction, tables, "t")
    plot_bland_altman(tmp_path / "ba.png", data, prediction, tables, "t")
    plot_residual_boxplot(tmp_path / "box.png", data, prediction, "t")
    plot_curve_grid(tmp_path / "curves.png", data, prediction, select_runs(data, 3), "t")
    assert plot_each_mapping(tmp_path / "each", data, prediction) == len(data.mappings)
    plot_traces(tmp_path / "traces.png", fitted, "t")
    plot_waterfall(tmp_path / "waterfall.png", fitted, "t")
    plot_cost_bar(tmp_path / "cost.png", data, prediction, "t")
    profiles = [profile(objective, best, k, n_points=3) for k in range(3)]
    plot_profiles(tmp_path / "profiles.png", profiles, [True] * 3, "t")
    plot_each_profile(tmp_path / "profiles", profiles, [True] * 3)
    rows = recovery_table(objective, best, objective.current(), fisher_table(objective, best))
    plot_recovery(tmp_path / "recovery.png", rows, "t")
    written = {p.name for p in tmp_path.rglob("*.png")}
    assert {"gof.png", "ba.png", "box.png", "curves.png", "traces.png", "waterfall.png"} <= written
    assert {"cost.png", "profiles.png", "recovery.png", "profile_Emax.png"} <= written
    assert all(p.stat().st_size > 3000 for p in tmp_path.rglob("*.png"))
    # what the figures hold: a row for every observable, a line for every run of the multistart, a panel
    # for every parameter
    assert len(drawn["curves.png"].axes) == len(data.observables) * len(select_runs(data, 3))
    assert len(drawn["traces.png"].axes[0].lines) == len(fitted.runs)
    waterfall = drawn["waterfall.png"].axes[0].lines[0]
    assert len(waterfall.get_ydata()) == len(fitted.runs) and list(waterfall.get_ydata()) == sorted(
        waterfall.get_ydata()
    )
    assert len([axis for axis in drawn["profiles.png"].axes if axis.get_visible()]) == len(profiles)


def test_variant_a_is_fitted_into_a_run(
    small_data: Path, small_config: DataConfig, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    """`--variant a_mechanistic`: a run directory with the record of the other variants, and the decision."""
    arguments = ["train", str(small_data), "--variant", "a_mechanistic"]
    main([*arguments, "--starts", "2", "--iterations", "30"])
    assert '"holds"' in capsys.readouterr().out
    # A has no network: no network file is asked for, none is written, and the folder has no network in it
    (run,) = (runs / "absorption" / "a_mechanistic").iterdir()
    record = json.loads((run / "run.json").read_text())
    assert record["variant"] == "a_mechanistic" and "training_seed" in record and record["network"] is None
    assert not (run / "network.toml").exists()
    assert set(record["fit"]["estimates"]) == {"ka", "CL", "Vplasma", "Emax", "EC50"}
    # the generating values are those of the model: every patient has them
    material = record["fit"]["recovery"]
    assert set(material) == {"parameters", "stages"} and material["stages"]
    found = recovery(material, default_protocol().hybrids.recovery_fold)
    assert 0.0 <= found["q"] <= 1.0 and found["e_kappa"] >= 0
    assert (run / COVARIANCE_FILE).is_file()
    assert (run / "validation.json").is_file()
    assert (run / "PK" / "optimization_result.tsv").is_file()
    # the fitted parameters are the weights, which every variant loads the same way
    _, learning, _, model = load(run)
    assert learning is None and model.error is None and model.predictor.output == "a_mechanistic"
    names = list(small_config.fit_parameters)
    np.testing.assert_allclose(
        np.asarray(model.predictor.p_fit), [record["fit"]["estimates"][name] for name in names]
    )


def test_the_network_file_belongs_to_the_networks(
    small_data: Path, small_network: Path, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit):
        main(["train", str(small_data), str(small_network), "--variant", "a_mechanistic"])
    assert "no network" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["train", str(small_data), "--variant", "b_simple_nn"])
    assert "needs a network file" in capsys.readouterr().err


def test_missing_values_do_not_split_the_simulation_of_the_runs(setup, fixed_config: DataConfig) -> None:
    """The runs of one signature share the grid of their points: a gap in a run costs no compilation."""
    noisy = dataclasses.replace(fixed_config, regime="noisy", missing_fraction=0.6)
    data = from_synthetic(generate_data(noisy), noisy, kinds=KINDS)
    complete = setup[0]
    groups = _groups(setup[1], data)
    assert len(groups) == len(_groups(setup[1], complete))
    # a point is read at the time of its own measurement
    for group in groups:
        np.testing.assert_array_equal(group.times[group.time_position], data.time[group.points])
