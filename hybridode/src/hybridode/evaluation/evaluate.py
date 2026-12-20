"""The final evaluation of a run: its quality on the test patients, which no decision has used."""

import dataclasses
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.config import ConfigError
from hybridode.data.dataset import SPLITS, TEST, TRAIN, VALID, Panel
from hybridode.data.fitdata import from_panel, panel_points
from hybridode.data.io import reference_scale
from hybridode.data.simulate import panel_model, simulate_panel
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
    scan_inputs,
)
from hybridode.evaluation.information import (
    fit_error_model,
    information_criteria,
    mean_nll,
    sigma_of,
)
from hybridode.evaluation.layer1 import Layer1, read_layer1
from hybridode.evaluation.pkpd_metrics import negative_share, pkpd_metrics, structure_checks
from hybridode.evaluation.plots import MANY_TIMES, plot_fits, plot_parity, spread_subjects
from hybridode.evaluation.report import render_report
from hybridode.evaluation.solver_checks import runtime, solver_checks
from hybridode.setup.load import load
from hybridode.shared.fit_metrics import fit_tables
from hybridode.shared.fit_plots import (
    plot_bland_altman,
    plot_curve_grid,
    plot_goodness_of_fit,
    plot_residual_boxplot,
    select_runs,
)
from hybridode.shared.metrics import panel_metrics, skill_score

#: the kind of the curves of every part of the split in the tables and figures of the fit
KINDS = {TRAIN: "training", VALID: "validation", TEST: "test"}
#: the simulations (columns) of the figure of the time courses; its rows are all observables
N_PATIENTS = 4


def split_metrics(
    prediction: np.ndarray,
    part: Panel,
    floors: np.ndarray,
    error_model: tuple[np.ndarray, np.ndarray],
    scale: np.ndarray | None = None,
    cumulative: tuple[str, ...] = (),
    layer1: Layer1 | None = None,
) -> dict:
    """The full set of measures of the predictions of one part of the split, per observable.

    On top of `panel_metrics` (with fold errors and coverage): the errors in AUC, Cmax and tmax,
    the share of negative predictions, the checks of the structure (`structure_checks`; `cumulative`
    names the observables which only accumulate), the negative log-likelihood per measurement, and the error
    against the data of the model which generated the data (the noise floor) with the skill against it.
    `scale` is the spread of the population which the normalized error and R2 relate to. The thresholds
    of the fold errors and of the coverage are those of `layer1`, by default the file of the repository.
    """
    layer1 = read_layer1() if layer1 is None else layer1
    metrics = panel_metrics(
        prediction,
        part,
        floors,
        sigma_of(prediction, *error_model),
        scale,
        layer1.folds,
        layer1.coverage_sd,
    )
    oracle = panel_metrics(part.y_clean, part)
    nll, negative = mean_nll(prediction, part, *error_model), negative_share(prediction, part)
    structure = structure_checks(prediction, part, floors, cumulative)
    for name, errors in pkpd_metrics(prediction, part).items():
        entry = metrics["observables"][name]
        entry |= errors | structure[name] | {"negative_share": negative[name], "nll": nll[name]}
        entry["rmse_data_oracle"] = oracle["observables"][name]["rmse_data"]
        entry["skill_data"] = skill_score(entry["rmse_data"], entry["rmse_data_oracle"])
    metrics["nll"] = nll["all"]
    return metrics


def _mechanistic_model(data, run: dict):
    """The mechanistic model of a run, or `None` if its file is not found.

    The copy of the data file in a run can lie where its path to the model does not lead, so the place where
    the model was found when the run was made (`model_path` of `run.json`) is tried second.
    """
    try:
        return panel_model(data)
    except ConfigError:
        path = run.get("model_path")
        if path is None or not Path(path).is_file():
            return None
        return panel_model(dataclasses.replace(data, model=dataclasses.replace(data.model, path=Path(path))))


def evaluate(directory: Path, layer1: Layer1 | None = None) -> dict:
    """Evaluates a trained run on the test patients, from its saved weights.

    Adds `test` and `evaluation` to `metrics.json` (`evaluation`: the same measures on the training
    and validation patients, the error model fitted to the training patients, the information
    criteria) and writes `report.md`, the three tables of the classical measures (`metrics.tsv`,
    `metrics_observables.tsv`, `metrics_mappings.tsv`, per part of the split and at the measured points,
    the format of the mechanistic baseline) and the figures `goodness_of_fit.png`, `bland_altman.png`,
    `residual_boxplot.png` and `curves.png` of them, and the two figures of the curve against the truth,
    `test_fits.png` (a few test patients between the sampling times) and `curve_parity.png` (all sampling
    times). Run it once the model and its setting are
    chosen: the test patients are for no decision. The measures are those of `layer1`, by default the file
    `configs/evaluation/layer1.toml`, which every variant is evaluated with.

    Returns:
        The measures per observable on the test patients, with the part of the split and the
        number of patients they were computed on.
    """
    data, learning, panel, model = load(directory)
    predict = jax.jit(lambda times, x: model.network.predict(times, x))
    times = jnp.asarray(panel.times)
    parts = {name: panel.subset(name) for name in SPLITS}
    predictions = {name: np.asarray(predict(times, jnp.asarray(part.x))) for name, part in parts.items()}
    layer1 = read_layer1() if layer1 is None else layer1
    floors = np.asarray(
        [layer1.floor_factor * observable.additive for observable in data.observables.values()]
    )
    additive, proportional = fit_error_model(predictions[TRAIN], parts[TRAIN])
    scale = reference_scale(data)
    cumulative = tuple(name for name, observable in data.observables.items() if observable.cumulative)
    splits = {
        name: split_metrics(
            predictions[name], parts[name], floors, (additive, proportional), scale, cumulative, layer1
        )
        for name in SPLITS
    }
    n_weights = sum(leaf.size for leaf in jax.tree.leaves(eqx.filter(model.network, eqx.is_inexact_array)))
    true_additive = np.asarray([observable.additive for observable in data.observables.values()])
    true_proportional = np.asarray([observable.proportional for observable in data.observables.values()])
    information = information_criteria(
        predictions[TRAIN],
        parts[TRAIN],
        additive,
        proportional,
        n_weights,
        sd=sigma_of(parts[TRAIN].y_clean, true_additive, true_proportional),
    ) | {
        "error_model": {
            name: {"additive": float(additive[k]), "proportional": float(proportional[k])}
            for k, name in enumerate(panel.y_names)
        },
        "floors": dict(zip(panel.y_names, floors.tolist(), strict=True)),
    }

    test, metrics = parts[TEST], splits[TEST]
    # what the solver costs and a prediction costs: on the test patients, and a batch of training patients
    solver = solver_checks(model.network, test, scale) if hasattr(model.network, "steps") else None
    cost = runtime(model.network, test, parts[TRAIN], learning.training.batch_size)
    path = directory / "metrics.json"
    record = json.loads(path.read_text()) if path.is_file() else {}
    record[TEST] = metrics
    record["evaluation"] = {"information": information, "solver": solver, "runtime": cost} | {
        name: splits[name] for name in SPLITS if name != TEST
    }
    path.write_text(json.dumps(record, indent=2) + "\n")

    run = json.loads((directory / "run.json").read_text())
    title = f"{data.name}, {learning.name}, {model.network.output}: test patients"
    header = [
        f"- data `{data.name}`, network `{learning.name}`, variant `{run.get('variant', 'simple_nn')}`"
        f" (`{model.network.output}`), commit `{run['commit'][:7]}`, training seed {run['training_seed']}",
        f"- patients: {', '.join(f'{name} {len(part.x)}' for name, part in parts.items())}",
        f"- trained with loss `{learning.training.loss}`, checkpoint chosen by `{learning.training.select}`, "
        f"noise `{learning.training.noise}`; the measures below are not the loss it optimized",
        "- tables of the measures at the measured points: `metrics.tsv`, `metrics_observables.tsv`, "
        "`metrics_mappings.tsv`",
        "- figures: `goodness_of_fit.png`, `bland_altman.png`, `residual_boxplot.png`, `curves.png` (every "
        "observable, the measured points), `test_fits.png` and `curve_parity.png` (the curve against the "
        "truth)",
        "- where and how the model is wrong: `error_over_time.png`, `error_by_input.png`, `calibration.png`, "
        "`pkpd_parity.png`, `extremes.png`, `scans.png` (with the model file); models which solve an ODE add "
        "`solver_steps.png`, the latent ODE `latent_inputs.png` (only where an observable is an input and "
        "there is an encoder) and the Neural ODE `field_check.png` (a diagnostic against the truth of "
        "simulated data, never a training target)",
    ]
    (directory / "report.md").write_text(
        render_report(
            f"Evaluation of {data.name}, {learning.name}", header, splits, information, solver, cost
        )
    )

    rows = spread_subjects(test, 4)
    # the grid form has no values between its times: it is drawn on them, with markers if they are few
    on_grid = model.network.output == "grid"
    n_shown = max(201, len(panel.times))
    shown = panel.times if on_grid else np.linspace(panel.times[0], panel.times[-1], n_shown)
    plot_fits(
        directory / "test_fits.png",
        test,
        rows,
        shown,
        np.asarray(predict(jnp.asarray(shown), jnp.asarray(test.x[rows]))),
        title,
        markers=on_grid and len(panel.times) <= MANY_TIMES,
    )
    # the classical measures and figures at the measured points: the format of the mechanistic baseline
    fit = from_panel(panel, data, KINDS)
    points = panel_points(panel, predict(times, jnp.asarray(panel.x)), KINDS)
    tables = fit_tables(fit, points, n_parameters=n_weights)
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
    plot_calibration(
        directory / "calibration.png", test, prediction, sigma_of(prediction, additive, proportional), title
    )
    plot_pkpd_parity(directory / "pkpd_parity.png", test, prediction, title)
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
        markers=on_grid and len(panel.times) <= MANY_TIMES,
        band=(dense - margin, dense + margin),
        column_titles=("best", "median", "worst"),
    )
    # the dose dependence and the covariate effects, against the mechanistic model, which needs its file
    mechanistic = _mechanistic_model(data, run)
    if mechanistic is not None:
        inputs = scan_inputs(parts[TRAIN].x)
        flat = inputs.reshape(-1, inputs.shape[-1])
        at_shown = dataclasses.replace(data, times=tuple(float(t) for t in shown))
        truth = simulate_panel(mechanistic, at_shown, flat)
        hat = np.asarray(predict(jnp.asarray(shown), jnp.asarray(flat)))
        shape = (*inputs.shape[:2], len(shown), -1)
        plot_scans(
            directory / "scans.png",
            shown,
            inputs,
            truth.reshape(shape),
            hat.reshape(shape),
            panel.x_names,
            panel.y_names,
            f"{title}: scans of the inputs",
        )
    # what is particular to the class of the model
    network = model.network
    if hasattr(network, "steps"):
        steps = np.asarray(eqx.filter_jit(network.steps)(times, jnp.asarray(test.x)))
        plot_solver_steps(directory / "solver_steps.png", steps, f"{title}: solver steps")
    if hasattr(network, "latent_start"):
        # the latent start depends on the patient only where an observable is part of the input vector
        # and an encoder reads it; without one it is a single vector and there is nothing to show
        if network.encoder is not None:
            z0 = np.asarray(jax.vmap(network.latent_start)(jnp.asarray(test.x)))
            plot_latent_inputs(
                directory / "latent_inputs.png", z0, test.x, panel.x_names, f"{title}: latent start"
            )
    elif hasattr(network, "initial"):
        true, learned = field_values(network, test)
        plot_field_check(
            directory / "field_check.png", true, learned, panel.y_names, f"{title}: learned field"
        )
    return metrics
