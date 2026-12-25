"""The final evaluation of a run: its quality on the test patients, which no decision has used."""

import dataclasses
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SPLITS, TEST, TRAIN, VALID, SyntheticData
from hybridode.data.fitdata import from_synthetic, synthetic_points
from hybridode.data.io import reference_scale, runs_dir
from hybridode.data.simulate import simulate_data
from hybridode.evaluation.extrapolation import extrapolation_metrics
from hybridode.evaluation.figures import (
    extreme_rows,
    field_values,
    plot_calibration,
    plot_error_by_input,
    plot_error_over_time,
    plot_field_check,
    plot_latent_inputs,
    plot_pkpd_parity,
    plot_scans,
    plot_solver_steps,
    plot_speed_accuracy,
    plot_violations,
    scan_inputs,
)
from hybridode.evaluation.fit_metrics import fit_tables
from hybridode.evaluation.fit_plots import (
    plot_bland_altman,
    plot_curve_grid,
    plot_goodness_of_fit,
    plot_residual_boxplot,
    select_runs,
)
from hybridode.evaluation.information import (
    fit_error_model,
    information_criteria,
    mean_nll,
    sigma_of,
)
from hybridode.evaluation.interpolation import interpolation_metrics
from hybridode.evaluation.oscillation import cycle_metrics, system_metrics
from hybridode.evaluation.pkpd_metrics import negative_share, pkpd_metrics, structure_checks
from hybridode.evaluation.plots import plot_fits, plot_parity, spread_subjects
from hybridode.evaluation.protocol import Protocol, read_protocol
from hybridode.evaluation.recovery import recovery
from hybridode.evaluation.report import render_report
from hybridode.evaluation.solver_checks import runtime, solver_checks
from hybridode.evaluation.surrogates import balance_terms, mass_balance, speed, violations
from hybridode.evaluation.uncertainty import (
    parameter_members,
    plot_interval_calibration,
    predictive_sources,
    score_sources,
)
from hybridode.setup.blocks.metrics import nan_mean, prediction_metrics, skill_score
from hybridode.setup.blocks.ode import current_solver
from hybridode.setup.blocks.weights import count_weights
from hybridode.setup.config import LearningConfig
from hybridode.setup.io.load import load
from hybridode.setup.io.runs import COVARIANCE_FILE
from hybridode.setup.variants import REGISTRY
from hybridode.setup.variants.a_mechanistic import VARIANT, MechanisticModel, case_model

#: the kind of the curves of every part of the split in the tables and figures of the fit
KINDS = {TRAIN: "training", VALID: "validation", TEST: "test"}
#: the simulations (columns) of the figure of the time courses; its rows are all observables
N_PATIENTS = 4


def split_metrics(
    prediction: np.ndarray,
    part: SyntheticData,
    floors: np.ndarray,
    error_model: tuple[np.ndarray, np.ndarray] | None,
    scale: np.ndarray | None = None,
    cumulative: tuple[str, ...] = (),
    protocol: Protocol | None = None,
    reference: np.ndarray | None = None,
    curve_metrics: str = "pk",
) -> dict:
    """The full set of measures of the predictions of one part of the split, per observable.

    On top of `prediction_metrics` (with fold errors and coverage): the errors in AUC, Cmax and tmax,
    the share of negative predictions, the checks of the structure (`structure_checks`; `cumulative`
    names the observables which only accumulate), the negative log-likelihood per measurement, and the error
    against the data of the model which generated the data (the noise floor) with the skill against it.
    `scale` is the spread of the population which the normalized error and R2 relate to. The thresholds
    of the fold errors and of the coverage are those of `protocol`, by default the file of the repository.
    `reference` is the prediction of the fitted mechanistic model (variant A) on the same patients: with it
    the error against the truth of A and the skill against it are added.
    """
    protocol = read_protocol() if protocol is None else protocol
    metrics = prediction_metrics(
        prediction,
        part,
        floors,
        sigma_of(prediction, *error_model) if error_model is not None else None,
        scale,
        protocol.layer1.fold_factors,
        protocol.layer1.coverage_sd,
    )
    oracle = prediction_metrics(part.y_clean, part)
    fitted = None if reference is None else prediction_metrics(reference, part, scale=scale)["observables"]
    nll = mean_nll(prediction, part, *error_model) if error_model is not None else {}
    negative = negative_share(prediction, part)
    structure = structure_checks(prediction, part, floors, cumulative)
    curve = cycle_metrics if curve_metrics == "oscillation" else pkpd_metrics
    for name, errors in curve(prediction, part).items():
        entry = metrics["observables"][name]
        entry |= errors | structure[name] | {"negative_share": negative[name]}
        if nll:
            entry["nll"] = nll[name]
        entry["rmse_data_oracle"] = oracle["observables"][name]["rmse_data"]
        entry["skill_data"] = skill_score(entry["rmse_data"], entry["rmse_data_oracle"])
        if fitted is not None:
            entry["rmse_truth_mechanistic"] = fitted[name]["rmse_truth"]
            entry["skill_truth_mechanistic"] = skill_score(entry["rmse_truth"], fitted[name]["rmse_truth"])
    if nll:
        metrics["nll"] = nll["all"]
    return metrics


def load_run(directory: Path) -> tuple[DataConfig, LearningConfig | None, SyntheticData, object]:
    """The data, the learning configuration, the synthetic data and the predictor of a run of any variant.

    The predictor has `predict(times, x)` and `output`. A run of the mechanistic model has no learning
    configuration (`None`) and its predictor is the ODE system with the fitted parameters.
    """
    data, learning, synthetic, model = load(directory)
    return data, learning, synthetic, model.predictor


def find_mechanistic(data: DataConfig, record: dict) -> Path | None:
    """The newest fit of variant A on the same synthetic data as a run, or `None` if there is none."""
    parent = runs_dir() / data.name / VARIANT
    for candidate in sorted(parent.iterdir(), reverse=True) if parent.is_dir() else []:
        path = candidate / "run.json"
        if path.is_file():
            found = json.loads(path.read_text())
            if (
                found.get("dataset") == record["dataset"]
                and found.get("fit", {}).get("estimates")
                and found.get("parameter_source", "fitted") == "fitted"
            ):
                return candidate
    return None


def surrogate_checks(
    directory: Path,
    data: DataConfig,
    synthetic: SyntheticData,
    network,
    generator,
    parts: dict[str, SyntheticData],
    prediction: np.ndarray,
    metrics: dict,
    floors: np.ndarray,
    cumulative: tuple[str, ...],
    scale: np.ndarray,
    protocol: Protocol,
) -> dict:
    """The speed against the mechanistic model, the mass balance and the violations of a surrogate.

    Writes `speed_accuracy.png` (with the model file, which the timing of the mechanistic model needs) and,
    if a patient breaks a rule, `violations.png` (an old file of
    a former evaluation is removed if none does). Both plotted coordinates use the same predictor.
    """
    test = parts[TEST]
    terms = balance_terms(data.balance, test, generator)
    tolerance = protocol.surrogates.mass_balance_tolerance
    found = violations(prediction, test, floors, cumulative, terms, tolerance)
    shown = directory / "violations.png"
    if not plot_violations(
        shown,
        test,
        prediction,
        found,
        terms,
        protocol.surrogates.violations_shown,
        f"{data.name}: test patients",
    ):
        shown.unlink(missing_ok=True)
    # the speed against the mechanistic model needs the model file; without it there is nothing to time
    timing = None
    if generator is not None:
        baseline = MechanisticModel.create(data, synthetic, {}, generator)
        timing = speed(network, baseline, test, protocol)
        reference = np.asarray(baseline.predict(jnp.asarray(test.times), jnp.asarray(test.x)))
        method = current_solver() if REGISTRY[network.output].uses_solver else "no solver"
        error = float(nan_mean(np.array([entry["nrmse_truth"] for entry in metrics["observables"].values()])))
        baseline_errors = prediction_metrics(reference, test, scale=scale)["observables"]
        baseline_error = float(
            nan_mean(np.array([entry["nrmse_truth"] for entry in baseline_errors.values()]))
        )
        points = {
            "mechanistic (A)": (timing["mechanistic_seconds_per_patient"], baseline_error),
            network.output: (timing["seconds_per_patient"], error),
        }
        plot_speed_accuracy(
            directory / "speed_accuracy.png",
            points,
            f"{data.name}: A {data.numerics.mechanistic_solver} vs {network.output} ({method})",
        )
    kinds = sorted({violation.kind for violation in found})
    return {
        "speed": timing,
        "mass_balance": mass_balance(prediction, test, terms, tolerance),
        "violations": {
            "patients": len({violation.row for violation in found}),
            "share": len({violation.row for violation in found}) / len(test.x),
            "kinds": kinds,
        },
    }


def evaluate(directory: Path, protocol: Protocol | None = None, mechanistic: Path | None = None) -> dict:
    """Evaluates a trained run on the test patients, from its saved weights.

    Adds `test` and `evaluation` to `metrics.json` (`evaluation`: the same measures on the training
    and validation patients, the error model fitted to the training patients, the information
    criteria) and writes `report.md`, the three tables of the classical measures (`metrics.tsv`,
    `metrics_observables.tsv`, `metrics_mappings.tsv`, per part of the split and at the measured points,
    the format of the mechanistic baseline) and the figures `goodness_of_fit.png`, `bland_altman.png`,
    `residual_boxplot.png` and `curves.png` of them, and the two figures of the curve against the truth,
    `test_fits.png` (a few test patients between the sampling times) and `curve_parity.png` (all sampling
    times). Run it once the model and its setting are chosen: the test patients are for no decision. A run of
    variant A (the fitted mechanistic model) is evaluated the same way, with the fitted parameters in place of
    the weights. The skill against the fitted model uses the fit `mechanistic` of variant A on the same
    synthetic data, by default the newest one there is. The measures are those of `protocol`, by default the
    file `configs/evaluation.toml`, which every variant is evaluated with.

    Returns:
        The measures per observable on the test patients, with the part of the split and the
        number of patients they were computed on.
    """
    data, learning, synthetic, network = load_run(directory)
    spec = REGISTRY[network.output]
    run = json.loads((directory / "run.json").read_text())
    is_a = spec.role == "mechanistic"
    fixed = is_a and not run.get("fit", {}).get("estimates")
    predict = jax.jit(lambda times, x: network.predict(times, x))
    times = jnp.asarray(synthetic.times)
    parts = {name: synthetic.subset(name) for name in SPLITS}
    predictions = {name: np.asarray(predict(times, jnp.asarray(part.x))) for name, part in parts.items()}
    protocol = read_protocol() if protocol is None else protocol
    # the columns of `synthetic` are the measured observables, which in a projection are not all of the file
    measured = [data.observables[name] for name in synthetic.y_names]
    floors = np.asarray([protocol.layer1.floor_factor * observable.additive for observable in measured])
    true_additive, true_proportional = data.noise(synthetic.y_names)
    additive, proportional = (
        (true_additive, true_proportional) if fixed else fit_error_model(predictions[TRAIN], parts[TRAIN])
    )
    deterministic = fixed and data.regime == "noise_free"
    scale = reference_scale(data)
    cumulative = tuple(
        name for name, observable in zip(synthetic.y_names, measured, strict=True) if observable.cumulative
    )
    # the fitted mechanistic model of the same synthetic data is the comparator of every other variant
    references = None
    if not is_a and "mechanistic" in protocol.layer2.skill_references:
        fitted = find_mechanistic(data, run) if mechanistic is None else mechanistic
        if fitted is not None:
            candidate = json.loads((fitted / "run.json").read_text())
            if not candidate.get("fit", {}).get("estimates") or candidate["dataset"] != run["dataset"]:
                raise ValueError("Skill requires a calibrated A on the same dataset")
            reference = load_run(fitted)[3]
            references = {
                name: np.asarray(reference.predict(times, jnp.asarray(part.x)))
                for name, part in parts.items()
            }
    splits = {
        name: split_metrics(
            predictions[name],
            parts[name],
            floors,
            None if deterministic else (additive, proportional),
            scale,
            cumulative,
            protocol,
            None if references is None else references[name],
            data.curve_metrics,
        )
        for name in SPLITS
    }
    n_weights = len(run.get("fit", {}).get("estimates", {})) if is_a else count_weights(network)
    information = {
        "model_parameters": n_weights,
        "fixed_parameters": len(data.parameters) - n_weights if is_a else 0,
        "estimated_parameters": n_weights if is_a else 0,
        "trained_weights": 0 if is_a else n_weights,
        "error_parameters": 0 if fixed else 2 * len(synthetic.y_names),
        "floors": dict(zip(synthetic.y_names, floors.tolist(), strict=True)),
        "error_model": {
            name: {"additive": float(additive[k]), "proportional": float(proportional[k])}
            for k, name in enumerate(synthetic.y_names)
        },
    }
    if not fixed:
        information.update(
            information_criteria(
                predictions[TRAIN],
                parts[TRAIN],
                additive,
                proportional,
                n_weights,
                sd=sigma_of(parts[TRAIN].y_clean, true_additive, true_proportional),
            )
        )
    information["noise_free"] = int(data.regime == "noise_free")
    generator = case_model(data, run)
    # the measures of the system as a whole, which belong to no single observable: the phase lag of the
    # paired cycles and the invariant, both stated by the data file and computed where it states them
    inputs = (
        None
        if generator is None
        else dict(zip(generator.module.INPUTS, np.asarray(generator.p).tolist(), strict=True))
    )
    for name, part in parts.items():
        splits[name]["system"] = system_metrics(predictions[name], part, data, inputs)
    test, metrics = parts[TEST], splits[TEST]
    # the error between the sampling times and beyond the window, where the model file gives the truth
    for name, errors in interpolation_metrics(network, data, generator, test, scale, protocol).items():
        metrics["observables"][name] |= errors
    for name, errors in extrapolation_metrics(network, data, generator, test, scale, protocol).items():
        metrics["observables"][name] |= errors
    # what the solver costs and a prediction costs: on the test patients, and a batch of training patients
    solver = solver_checks(network, test, scale, protocol) if spec.trained and spec.uses_solver else None
    cost = runtime(
        network,
        test,
        parts[TRAIN],
        data.simulation_batch_size if is_a else learning.training.batch_size,
        protocol.surrogates.speed_repeats,
        gradient_enabled=not fixed,
    )
    # the intervals of the test patients, each with its source of the uncertainty
    spread = None
    if is_a and (directory / COVARIANCE_FILE).is_file():
        draws = parameter_members(directory, data, network, synthetic, test.x, protocol)
        spread = draws.var(axis=0, ddof=1)
    uncertainty = None
    if not deterministic:
        sources = predictive_sources(predictions[TEST], spread, additive, proportional)
        uncertainty = score_sources(sources, test, protocol)
        plot_interval_calibration(
            directory / "interval_calibration.png",
            sources,
            test,
            f"{data.name}: intervals of the test patients",
        )
    surrogate = None
    if not is_a:
        surrogate = surrogate_checks(
            directory,
            data,
            synthetic,
            network,
            generator,
            parts,
            predictions[TEST],
            metrics,
            floors,
            cumulative,
            scale,
            protocol,
        )
    path = directory / "metrics.json"
    record = json.loads(path.read_text()) if path.is_file() else {}
    record[TEST] = metrics
    recovered = (
        recovery(run["fit"]["recovery"], protocol.hybrids.recovery_fold)
        if is_a and run.get("fit", {}).get("recovery")
        else None
    )
    record["evaluation"] = {
        "information": information,
        "noise_free": int(data.regime == "noise_free"),
        "solver": solver,
        "runtime": cost,
        "surrogate": surrogate,
        "recovery": recovered,
        "uncertainty": uncertainty,
    } | {name: splits[name] for name in SPLITS if name != TEST}
    path.write_text(json.dumps(record, indent=2) + "\n")

    name = data.name if is_a else f"{data.name}, {learning.name}"
    title = f"{name}, {network.output}: test patients"
    how = (
        "Mechanistic reference with known parameters"
        if fixed
        else (
            f"fitted, not trained: the parameters {', '.join(run['fit']['estimates'])} by the strategy "
            f"`{run['fit']['strategy']}`; the measures below are those of the fitted model"
            if is_a
            else f"trained with loss `{learning.training.loss}`, "
            f"checkpoint chosen by `{learning.training.select}`, noise `{learning.training.noise}`; "
            "the measures below are not the loss it optimized"
        )
    )
    header = [
        f"- data `{data.name}`, "
        + ("no network, " if is_a else f"network `{learning.name}`, ")
        + f"variant `{network.output}`,"
        f" commit `{run['commit'][:7]}`, training seed {run['training_seed']}",
        f"- patients: {', '.join(f'{name} {len(part.x)}' for name, part in parts.items())}",
        f"- {how}",
        "- tables of the measures at the measured points: `metrics.tsv`, `metrics_observables.tsv`, "
        "`metrics_mappings.tsv`",
        "- figures: `goodness_of_fit.png`, `bland_altman.png`, `residual_boxplot.png`, `curves.png` (every "
        "observable, the measured points), `test_fits.png` and `curve_parity.png` (the curve against the "
        "truth)",
        "- where and how the model is wrong: `error_over_time.png`, `error_by_input.png`, `calibration.png`, "
        "`extremes.png`, `scans.png` (with the model file). Trained ODEs add "
        "`solver_steps.png`, the latent ODE `latent_inputs.png` (only where an observable is an input and "
        "there is an encoder) and the Neural ODE `field_check.png` (a diagnostic against the truth of "
        "simulated data, never a training target)",
    ]
    if fixed:
        header[-1] = (
            "- Additional diagnostics include input scans, trajectory extremes and endpoint or cycle parity."
        )
    (directory / "report.md").write_text(
        render_report(
            f"Evaluation of {name}",
            header,
            splits,
            information,
            solver,
            cost,
            protocol,
            surrogate=surrogate,
            recovery=recovered,
            uncertainty=uncertainty,
        )
    )

    rows = spread_subjects(test, 4)
    n_shown = max(201, len(synthetic.times))
    shown = np.linspace(synthetic.times[0], synthetic.times[-1], n_shown)
    plot_fits(
        directory / "test_fits.png",
        test,
        rows,
        shown,
        np.asarray(predict(jnp.asarray(shown), jnp.asarray(test.x[rows]))),
        title,
    )
    # the classical measures and figures at the measured points: the format of the mechanistic baseline
    fit = from_synthetic(synthetic, data, KINDS)
    points = synthetic_points(synthetic, predict(times, jnp.asarray(synthetic.x)), KINDS)
    tables = fit_tables(fit, points, n_parameters=n_weights)
    if fixed:
        for row in tables.kinds:
            for column in ("AIC", "BIC", "AIC_sd", "BIC_sd"):
                row.pop(column, None)
    tables.write(directory)
    plot_goodness_of_fit(directory / "goodness_of_fit.png", fit, points, tables, title)
    plot_bland_altman(directory / "bland_altman.png", fit, points, tables, title)
    plot_residual_boxplot(directory / "residual_boxplot.png", fit, points, title)
    plot_curve_grid(directory / "curves.png", fit, points, select_runs(fit, N_PATIENTS, KINDS[TEST]), title)
    plot_parity(directory / "curve_parity.png", test, predictions[TEST], f"{title}, curve against the truth")

    # where and how the model is wrong, for every model
    prediction = predictions[TEST]
    plot_error_over_time(directory / "error_over_time.png", test, prediction, title)
    plot_error_by_input(directory / "error_by_input.png", test, prediction, scale, title)
    if not deterministic:
        plot_calibration(
            directory / "calibration.png",
            test,
            prediction,
            sigma_of(prediction, additive, proportional),
            title,
        )
    oscillation = data.curve_metrics == "oscillation"
    plot_pkpd_parity(
        directory / ("cycle_parity.png" if oscillation else "pkpd_parity.png"),
        test,
        prediction,
        title,
        oscillation,
    )
    extremes = extreme_rows(test, prediction, scale)
    dense = np.asarray(predict(jnp.asarray(shown), jnp.asarray(test.x[extremes])))
    margin = 2 * sigma_of(dense, additive, proportional)
    plot_fits(
        directory / "extremes.png",
        test,
        extremes,
        shown,
        dense,
        f"{title}: best, median and worst patient, with two standard deviations of the error model",
        band=(dense - margin, dense + margin),
        column_titles=("best", "median", "worst"),
    )
    # the dose dependence and the covariate effects, against the mechanistic model, which needs its file
    if generator is not None:
        inputs = scan_inputs(parts[TRAIN].x)
        flat = inputs.reshape(-1, inputs.shape[-1])
        at_shown = dataclasses.replace(data, times=tuple(float(t) for t in shown))
        truth = simulate_data(generator, at_shown, flat)
        hat = np.asarray(predict(jnp.asarray(shown), jnp.asarray(flat)))
        shape = (*inputs.shape[:2], len(shown), -1)
        plot_scans(
            directory / "scans.png",
            shown,
            inputs,
            truth.reshape(shape),
            hat.reshape(shape),
            synthetic.x_names,
            synthetic.y_names,
            f"{title}: scans of the inputs",
        )
    # what is particular to the class of the model
    if spec.trained and spec.uses_solver:
        steps = np.asarray(eqx.filter_jit(network.steps)(times, jnp.asarray(test.x)))
        plot_solver_steps(directory / "solver_steps.png", steps, f"{title}: solver steps")
    if "latent_inputs" in spec.diagnostics and network.encoder is not None:
        # the latent start depends on the patient only where an observable is part of the input vector
        # and an encoder reads it; without one it is a single vector and there is nothing to show
        z0 = np.asarray(jax.vmap(network.latent_start)(jnp.asarray(test.x)))
        plot_latent_inputs(
            directory / "latent_inputs.png", z0, test.x, synthetic.x_names, f"{title}: latent start"
        )
    if "field_check" in spec.diagnostics:
        true, learned = field_values(network, test)
        plot_field_check(
            directory / "field_check.png", true, learned, synthetic.y_names, f"{title}: learned field"
        )
    return metrics
