"""The final evaluation of a run: its quality on the test patients, which no decision has used."""

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.dataset import SPLITS, TEST, TRAIN, Panel
from hybridode.data.io import reference_scale
from hybridode.evaluation.information import (
    fit_error_model,
    information_criteria,
    mean_nll,
    sigma_of,
)
from hybridode.evaluation.pkpd_metrics import negative_share, pkpd_metrics, structure_checks
from hybridode.evaluation.plots import MANY_TIMES, plot_fits, plot_parity, plot_residuals, spread_subjects
from hybridode.evaluation.report import render_report
from hybridode.evaluation.solver_checks import runtime, solver_checks
from hybridode.setup.load import load
from hybridode.shared.metrics import panel_metrics, skill_score

#: a measurement below this many times the additive noise is noise, and enters no ratio
FLOOR_FACTOR = 3.0


def split_metrics(
    prediction: np.ndarray,
    part: Panel,
    floors: np.ndarray,
    error_model: tuple[np.ndarray, np.ndarray],
    scale: np.ndarray | None = None,
    cumulative: tuple[str, ...] = (),
) -> dict:
    """The full set of measures of the predictions of one part of the split, per observable.

    On top of `panel_metrics` (with fold errors and coverage): the errors in AUC, Cmax and tmax,
    the share of negative predictions, the checks of the structure (`structure_checks`; `cumulative`
    names the observables which only accumulate), the negative log-likelihood per measurement, and the error
    against the data of the model which generated the data (the noise floor) with the skill against it.
    `scale` is the spread of the population which the normalized error and R2 relate to.
    """
    metrics = panel_metrics(prediction, part, floors, sigma_of(prediction, *error_model), scale)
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


def evaluate(directory: Path) -> dict:
    """Evaluates a trained run on the test patients, from its saved weights.

    Adds `test` and `evaluation` to `metrics.json` (`evaluation`: the same measures on the training
    and validation patients, the error model fitted to the training patients, the information
    criteria) and writes `report.md`, `test_fits.png`, `test_parity.png` and `test_residuals.png`.
    Run it once the model and its setting are chosen: the test patients are for no decision.

    Returns:
        The measures per observable on the test patients, with the part of the split and the
        number of patients they were computed on.
    """
    data, learning, panel, model = load(directory)
    predict = jax.jit(lambda times, x: model.network.predict(times, x))
    times = jnp.asarray(panel.times)
    parts = {name: panel.subset(name) for name in SPLITS}
    predictions = {name: np.asarray(predict(times, jnp.asarray(part.x))) for name, part in parts.items()}
    floors = np.asarray([FLOOR_FACTOR * observable.additive for observable in data.observables.values()])
    additive, proportional = fit_error_model(predictions[TRAIN], parts[TRAIN])
    scale = reference_scale(data)
    cumulative = tuple(name for name, observable in data.observables.items() if observable.cumulative)
    splits = {
        name: split_metrics(
            predictions[name], parts[name], floors, (additive, proportional), scale, cumulative
        )
        for name in SPLITS
    }
    n_weights = sum(leaf.size for leaf in jax.tree.leaves(eqx.filter(model.network, eqx.is_inexact_array)))
    information = information_criteria(
        predictions[TRAIN], parts[TRAIN], additive, proportional, n_weights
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
        "- figures of the test patients: `test_fits.png`, `test_parity.png`, `test_residuals.png`",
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
    plot_parity(directory / "test_parity.png", test, predictions[TEST], f"{title}, all sampling times")
    plot_residuals(directory / "test_residuals.png", test, predictions[TEST], f"{title}, residuals")
    return metrics
