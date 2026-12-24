"""The report of a run: the same measures for every model, on the training, validation and test patients.

Every model writes this format, so the surrogates, the hybrid models and the mechanistic reference stand
in one table without conversion. The report is generated from the numbers of the run, with the definitions
printed beside them, and states which parts of the evaluation protocol it does not produce.
"""

from hybridode.data.dataset import SPLITS
from hybridode.evaluation.protocol import Protocol, default_protocol

#: layer of the protocol, label, key path in the metrics of an observable, format. Layer 1 is the classical
#: PK/PD layer against the measured points, layer 2 the truth of simulated data, layer 3 the add-ons
Row = tuple[int, str, tuple[str, ...], str]

_HEAD: tuple[Row, ...] = (
    (1, "RMSE against the data", ("rmse_data",), ".4g"),
    (1, "MAE against the data", ("mae_data",), ".4g"),
    (1, "geometric mean fold error, GMFE (spread)", ("fold", "gmfe"), ".3f"),
    (1, "average fold error, AFE (bias)", ("fold", "afe"), ".3f"),
)
_MIDDLE: tuple[Row, ...] = (
    (1, "RMSE of the logarithms", ("fold", "log_rmse"), ".4g"),
    (1, "normalized absolute error", ("fold", "nae"), ".4g"),
    (1, "measurements in the fold errors", ("fold", "n"), "d"),
)
_TAIL: tuple[Row, ...] = (
    (1, "relative error of the AUC", ("auc_rel_error",), ".4g"),
    (1, "relative error of Cmax", ("cmax_rel_error",), ".4g"),
    (1, "error of tmax, in the units of the time", ("tmax_error",), ".4g"),
    (2, "RMSE against the data, generating model (noise floor)", ("rmse_data_oracle",), ".4g"),
    (2, "skill against the generating model, on the data error", ("skill_data",), ".3f"),
    (2, "RMSE against the truth, measured points", ("rmse_truth",), ".4g"),
    (2, "standard deviation of the truth in the population", ("truth_std",), ".4g"),
    (2, "normalized RMSE against the truth, measured points", ("nrmse_truth",), ".4g"),
    (2, "R2 against the truth, measured points", ("r2_truth",), ".5f"),
    (2, "MAE against the truth, measured points", ("mae_truth",), ".4g"),
    (2, "RMSE of the curve against the truth, all sampling times", ("rmse_curve",), ".4g"),
    (2, "normalized RMSE of the curve against the truth", ("nrmse_curve",), ".4g"),
    (2, "R2 of the curve against the truth", ("r2_curve",), ".5f"),
    (2, "MAE of the curve against the truth", ("mae_curve",), ".4g"),
    (2, "RMSE beyond the sampling window against the truth", ("rmse_extrap",), ".4g"),
    (2, "normalized RMSE beyond the sampling window", ("nrmse_extrap",), ".4g"),
    (3, "negative log-likelihood per measurement", ("nll",), ".4f"),
    (3, "share of negative predictions", ("negative_share",), ".4g"),
    (3, "share of patients with a prediction above the floor at the dose", ("before_dose_share",), ".4g"),
    (3, "share of patients whose cumulative amount decreases", ("decrease_share",), ".4g"),
)

#: the rows against the fitted mechanistic model (variant A), which only the other variants have
_MECHANISTIC: tuple[Row, ...] = (
    (2, "RMSE against the truth, fitted mechanistic model (A)", ("rmse_truth_mechanistic",), ".4g"),
    (2, "skill against the fitted mechanistic model (A), on the truth", ("skill_truth_mechanistic",), ".3f"),
)


def rows(protocol: Protocol) -> tuple[Row, ...]:
    """The rows of the report with the thresholds of the protocol: the shares within a fold and a width."""
    folds = tuple(
        (1, f"share within {factor:g}-fold", ("fold", f"within_{factor:g}"), ".3f")
        for factor in protocol.layer1.fold_factors
    )
    widths = tuple(
        (
            1,
            f"share within {width:g} standard deviation{'' if width == 1 else 's'}",
            (f"coverage_{width:g}sd",),
            ".3f",
        )
        for width in protocol.layer1.coverage_sd
    )
    tail = list(_TAIL)
    if "mechanistic" in protocol.layer2.skill_references:
        at = next(i for i, row in enumerate(tail) if row[2] == ("skill_data",)) + 1
        tail[at:at] = _MECHANISTIC
    return (*_HEAD, *folds, *_MIDDLE, *widths, *tail)


SOLVER_DEFINITIONS = (
    "The evaluations of the right-hand side are counted while the solve runs, patient by patient, so the "
    "count is the patient's own and not that of the slowest patient of a batch. The backward evaluations are "
    "those of the gradient of the mean squared error on top of its own forward pass. The numerical error "
    "compares the prediction with the one at a tenth of the tolerances: `e_num` is the root mean square of "
    "the distance over all sampling times (so a peak cannot vanish behind a decayed end), and the error "
    "against the truth must be the same at both tolerances. The solver swap predicts with "
    "another solver of the same order, and the difference is the error with the trained solver minus the "
    "error with the other: a model which has learned to compensate the errors of its solver loses accuracy "
    "with another.",
    "The times are the shortest of three runs after the compilation, on the device named. The memory is "
    "reported where the device reports it; the CPU does not.",
)

DEFINITIONS = (
    "Only measured points are evaluated: RMSE and MAE against the data, and against the truth (the simulated "
    "values without noise) of layer 2, use the measurements which exist. The error of the curve against the "
    "truth is the one exception and is named as such: it uses all sampling times of the synthetic data, also "
    "those where nothing was measured, and checks the curve between them. The noise is a lower bound "
    "of the error against the data. Layer 1 is the classical PK/PD measures against the measured points, "
    "layer 2 the truth of simulated data, layer 3 the add-ons of the model class.",
    "The error beyond the sampling window is the RMSE against the truth at equally spaced times after the "
    "last sampling time (the end of `[extrapolation] stop` of the data file, by default the window length "
    "again), the model predicting window and horizon in one go. The spline (C) is defined on the window "
    "only and has no value there; its cell is empty.",
    "Every interval states which uncertainty it holds. `measurement` is the noise of the data, the error "
    "model fitted to the training patients around the prediction of the model: it holds no uncertainty about "
    "the model. `measurement + parameter` adds the spread of the parameters: for the fitted mechanistic "
    "model the spread of predictions of parameter vectors drawn from its Fisher covariance, for the "
    "networks the spread of the models of a deep ensemble over the fresh seeds (the final runs of a "
    "Single-Variant Report; the spread of an ensemble is no Bayesian posterior). The structural "
    "uncertainty of the model is held by "
    "none of them. The coverage of an interval is the share of the measurements inside it, and is never "
    "read without its mean width; the NLL is per measurement, the CRPS of a Gaussian predictive "
    "distribution (the absolute error without spread), both lower is better.",
    "Normalized RMSE is the RMSE against the truth divided by the standard deviation of the simulated values "
    "of the observable in the population (patients and sampling times), the same number for every part of "
    "the split and every model; R2 is one minus its square. The population value comes from a reference "
    "sample of 5000 patients simulated from the data configuration, none of them a patient of the "
    "synthetic data.",
    "The skill is `1 - RMSE / RMSE of the generating model`, both against the data: zero is the noise floor, "
    "negative values are the distance to it. The skill against the fitted mechanistic model (A) is "
    "`1 - RMSE / RMSE of A`, both against the truth, on the same patients: positive means closer to the "
    "truth than the mechanistic model fitted to the same training patients, which is the comparator to "
    "match or beat.",
    "Fold errors compare the prediction with the measurement. Only measurements of at least the floor (three "
    "times the additive noise of the observable) count, and a prediction below the floor is raised to it. "
    "The average fold error AFE is `exp(mean(ln(prediction / measurement)))`, the bias (below one the model "
    "underpredicts), the geometric mean fold error GMFE `exp(mean(|ln(prediction / measurement)|))`, the "
    "spread (at least one), the normalized absolute error the mean of "
    "`|prediction - measurement| / measurement`.",
    "The shares within a standard deviation use `sigma = additive + proportional * |prediction|` of the "
    "error model fitted to the training patients (below); under the true error model they are 0.68 and 0.95. "
    "They say nothing about the shape of a profile, because the points of one patient are not independent.",
    "AUC is the trapezoidal area over the sampling window, Cmax the largest value and tmax its time, on the "
    "sampling times, for the prediction and for the truth; the errors are means over the patients, relative "
    "for AUC and Cmax and absolute for tmax. The resolution of tmax is the grid.",
    "The negative log-likelihood per measurement and AIC_nll and BIC_nll use the error model fitted to "
    "the training residuals with the predictions held fixed, for every model the same kind of likelihood "
    "whatever the loss was; their parameter count is the trainable weights plus two parameters of the "
    "error model per observable. AIC_fit and BIC_fit are the formula of the published fit of the "
    "mechanistic model, `n ln(MSE) + 2 k` and `n ln(MSE) + k ln(n)`, and AIC_sd and BIC_sd the common "
    "formula, the squared residuals over the known standard deviation of the measurements plus the same "
    "penalty; both count the trainable weights only. The three need not agree. The number of data points "
    "`n_fit` is the number of measurements; the points of a curve are correlated, so it overstates the "
    "information in the data and the BIC penalty with it. AIC and BIC are reported and never used to "
    "choose.",
)

STRUCTURE = (
    "The checks of the structure are counts of what nothing in a surrogate forbids, and a count of zero is a "
    "result. A negative prediction is counted for an observable whose simulated values never are negative. "
    "The share before the dose applies to an observable which is below its floor at the first sampling time "
    "(the time of the dose) in every patient, such as a concentration of a substance which has not been "
    "given yet: it counts the patients with a prediction above the floor there. The decrease applies to "
    "the observables which the data file marks `cumulative = true`, amounts which only accumulate, such "
    "as an excreted amount: it counts the patients whose prediction falls by more than the floor between two "
    "sampling times. An empty cell means that the check does not apply to that observable.",
    "The training patients fit the weights and the validation patients chose the setting and the "
    "checkpoint, so the numbers of both columns are optimistic and are marked as such; "
    "only the test patients took part in no decision.",
    "A variant with a hidden state (the LatentODE-Proxy) has no quantity to read off its state: "
    "the state is not unique, another encoder, right-hand side and decoder describe the same observables "
    "with a rotated or rescaled state, and it has no meaning. Only the observables are reported.",
    "Left out on purpose, with the reason: accuracy, F1 and AUROC (the outputs are continuous, not classes), "
    "bits per dimension and the KL divergence as a density fit (the model is a curve, not a density), the "
    "expected calibration error (there is no predictive distribution to calibrate), MASE (the sampling "
    "is not a series to forecast) and a bias-variance decomposition as a standard row (it needs many trained "
    "models per row; the learning curve over the amount of data shows the same question). A measure returns "
    "when its precondition returns.",
)

NOT_PRODUCED = (
    "Not applicable by the specification (`05-evaluation.md` 2.3): the visual predictive check and NPDE, "
    "which need a population model with random effects, and the structural part of the uncertainty, which "
    "no single-model method holds (side by side comparison of the variants is its proxy). Where a check "
    "needs a statement of the data file, an empty or `not applicable` cell says it has none: the mass "
    "balance needs `[balance]` and all its amounts among the measured observables. The intervals of a "
    "single run hold the measurement noise only; the parameter uncertainty of a network comes from "
    "the deep ensemble of the final runs in the Single-Variant Report, that of the mechanistic model from "
    "its Fisher covariance (its profile "
    "likelihoods are in the walk-through of A, not propagated).",
)


def _get(metrics: dict, path: tuple[str, ...]) -> float | None:
    for key in path:
        if not isinstance(metrics, dict) or key not in metrics:
            return None
        metrics = metrics[key]
    return metrics


def _empty(value: float | None) -> bool:
    """Whether a measure does not apply: it is missing or `nan`."""
    return value is None or value != value


def _cell(value: float | None, spec: str) -> str:
    return "" if _empty(value) else format(value, spec)


def _information_lines(information: dict) -> list[str]:
    """The rows of the three versions of AIC and BIC."""
    versions = (
        ("AIC_fit, BIC_fit: `n ln(MSE) + penalty`, as in the published fit", "aic_fit", "bic_fit"),
        ("AIC_nll, BIC_nll: likelihood under the fitted error model", "aic", "bic"),
        ("AIC_sd, BIC_sd: squared residuals over the known standard deviation", "aic_sd", "bic_sd"),
    )
    return [
        f"| {label} | {information[aic]:.1f} | {information[bic]:.1f} |"
        for label, aic, bic in versions
        if aic in information
    ]


def _solver_lines(solver: dict) -> list[str]:
    """The table of the solver of a model which solves an ODE."""
    evaluations, error, swap = solver["evaluations"], solver["numerical_error"], solver["solver_swap"]
    lines = [
        "| evaluations of the right-hand side per patient, forward "
        f"(mean, largest of {evaluations['patients']}) | "
        f"{evaluations['forward']['mean']:.0f}, {evaluations['forward']['max']} |",
        "| evaluations on top of them for the gradient, backward (mean, largest) | "
        f"{evaluations['backward']['mean']:.0f}, {evaluations['backward']['max']} |",
        f"| largest change of the prediction at {error['factor']:g} times stricter tolerances, "
        "in units of the scale | "
        f"{error['max_difference']:.3g} |",
        f"| numerical error e_num, root mean square of the change over all times, at {error['factor']:g} "
        "times stricter tolerances, in units of the scale (mean over the patients, largest patient) | "
        f"{error['e_num']:.3g}, {error['e_num_max_patient']:.3g} |",
        "| largest change of the whole state vector at one time, in units of the scale | "
        f"{error['max_distance']:.3g} |",
    ]
    for name, entry in error["nrmse_truth"].items():
        lines.append(
            f"| normalized RMSE of {name} at the run's tolerances, at the stricter ones, the difference | "
            f"{entry['trained']:.4g}, {entry['strict']:.4g}, {entry['delta']:+.2g} |"
        )
    for name, entry in swap["nrmse_truth"].items():
        lines.append(
            f"| normalized RMSE of {name} with the trained solver, with {swap['solver']}, the difference | "
            f"{entry['trained']:.4g}, {entry['swapped']:.4g}, {entry['delta']:+.2g} |"
        )
    return lines


def _runtime_lines(cost: dict) -> list[str]:
    """The table of what a prediction and a gradient cost."""
    memory = cost["peak_memory_bytes"]
    return [
        f"| device | {cost['device']} |",
        f"| time of a prediction per patient, after the compilation ({cost['patients']} patients at once) | "
        f"{1000 * cost['predict_seconds_per_patient']:.3g} ms |",
        f"| time of the gradient of one batch of {cost['batch']} patients, after the compilation | "
        + (
            "none: the model has no free parameter"
            if cost["gradient_seconds_per_batch"] is None
            else f"{1000 * cost['gradient_seconds_per_batch']:.3g} ms"
        )
        + " |",
        "| peak memory | "
        + ("not reported by this device" if memory is None else f"{memory / 2**20:.0f} MiB")
        + " |",
    ]


def _surrogate_lines(surrogate: dict) -> list[str]:
    """The table of the speed, the mass balance and the violations of a surrogate."""
    timing, balance, found = surrogate["speed"], surrogate["mass_balance"], surrogate["violations"]
    lines = (
        [
            f"| device | {timing['device']} |",
            "| time of a prediction per patient, the surrogate | "
            f"{1000 * timing['seconds_per_patient']:.3g} ms |",
            "| time of a prediction per patient, the mechanistic model, the same patients and device | "
            f"{1000 * timing['mechanistic_seconds_per_patient']:.3g} ms |",
            f"| speed-up of the surrogate | {timing['speedup']:.3g} times |",
        ]
        if timing
        else ["| speed against the mechanistic model | not timed: the model file was not found |"]
    )
    if balance["applicable"]:
        lines += [
            f"| patients whose mass balance is off by more than {balance['tolerance']:g} of the dose | "
            f"{balance['share']:.3f} |",
            f"| largest deviation of the mass balance, relative to the dose (the truth: "
            f"{balance['truth_max_relative']:.2g}) | {balance['max_relative']:.3g} |",
        ]
    else:
        lines.append(
            "| mass balance | not applicable: the data file states none, or an amount is not measured |"
        )
    kinds = ", ".join(found["kinds"]) if found["kinds"] else "none"
    lines.append(f"| patients with a violation (of: {kinds}) | {found['share']:.3f} |")
    return lines


def _recovery_lines(recovery: dict) -> list[str]:
    """The table of the recovery of the generating parameters."""
    lines = [
        f"| summed squared error of the logarithms, e_kappa | {recovery['e_kappa']:.3g} |",
        f"| recovery rate Q, the share of the {recovery['starts']} starts with every parameter within "
        f"{recovery['fold']:g}-fold of the reference | {recovery['q']:.3f} |",
        f"| share of the Fisher intervals which contain the reference | {recovery['ci_coverage']:.3f} |",
    ]
    for row in recovery["parameters"]:
        lines.append(
            f"| {row['parameter']}: estimate, reference, error of the logarithm | "
            f"{row['estimate']:.4g}, {row['truth']:.4g}, {row['error']:+.3f} |"
        )
    return lines


def _uncertainty_lines(uncertainty: dict) -> list[str]:
    """One table per source of the scores of the intervals: NLL, CRPS, coverage with the mean width."""
    lines = []
    for source, scores in uncertainty.items():
        levels = list(scores["pooled"]["coverage"])
        lines += [
            f"## Intervals of the test patients, source of the uncertainty: {source}",
            "",
            "| observable | NLL | CRPS | "
            + " | ".join(f"coverage {level}, mean width" for level in levels)
            + " |",
            "| --- | --- | --- |" + " --- |" * len(levels),
        ]
        for name, entry in {**scores["observables"], "all": scores["pooled"]}.items():
            cells = " | ".join(
                f"{entry['coverage'][level]:.3f}, {entry['width'][level]:.3g}" for level in levels
            )
            lines.append(f"| {name} | {entry['nll']:.4g} | {entry['crps']:.4g} | {cells} |")
        lines.append("")
    return lines


def render_report(
    title: str,
    header: list[str],
    splits: dict[str, dict],
    information: dict,
    solver: dict | None = None,
    cost: dict | None = None,
    protocol: Protocol | None = None,
    surrogate: dict | None = None,
    recovery: dict | None = None,
    uncertainty: dict | None = None,
) -> str:
    """The markdown report.

    Args:
        title: Title of the report.
        header: Lines about the run (data, network, variant, seeds), in front of the tables.
        splits: The metrics of `prediction_metrics` extended by the evaluation, by part of the split.
        information: The criteria of `information.information_criteria` with the fitted error model.
        solver: The checks of `solver_checks.solver_checks` of a model which solves an ODE, else `None`.
        cost: The cost of a prediction of `solver_checks.runtime`, or `None`.
        protocol: The thresholds of the rows; by default those of the repository.
        surrogate: The checks of a surrogate against the mechanistic model (`evaluate.surrogate_checks`), or
            `None`.
        recovery: The recovery of the generating parameters by variant A (`mechanistic.recovery`), or `None`.
        uncertainty: The scores of the intervals by source (`uncertainty.score_sources`), or `None`.
    """
    protocol = default_protocol() if protocol is None else protocol
    lines = [f"# {title}", "", *header, ""]
    lines += [
        "The training patients fit the weights, the validation patients chose the setting and the checkpoint,"
        " so both are optimistic; the test patients took part in no decision.",
        "",
    ]
    parts = [part for part in SPLITS if part in splits]
    heads = [f"{part} (optimistic)" if splits[part].get("optimistic") else part for part in parts]
    for name in splits[parts[0]]["observables"]:
        lines += [
            f"## {name}",
            "",
            "| layer | measure | " + " | ".join(heads) + " |",
            "| --- | --- |" + " --- |" * len(parts),
        ]
        for layer, label, path, spec in rows(protocol):
            values = [_get(splits[part]["observables"][name], path) for part in parts]
            if all(_empty(value) for value in values):
                continue
            lines.append(
                f"| {layer} | {label} | " + " | ".join(_cell(value, spec) for value in values) + " |"
            )
        lines.append("")
    lines += [
        "## Information criteria, training patients",
        "",
        "| parameters k | data points n_fit | patients | log-likelihood |",
        "| --- | --- | --- | --- |",
        f"| {information['k']} | {information['n_fit']} | {information['n_subjects']} | "
        f"{information['log_likelihood']:.1f} |",
        "",
        "| version | AIC | BIC |",
        "| --- | --- | --- |",
        *_information_lines(information),
        "",
        *(
            [
                "## Solver, on the test patients",
                "",
                "| measure | value |",
                "| --- | --- |",
                *_solver_lines(solver),
                "",
            ]
            if solver
            else []
        ),
        *(
            [
                "## Cost, on the test patients",
                "",
                "| measure | value |",
                "| --- | --- |",
                *_runtime_lines(cost),
                "",
            ]
            if cost
            else []
        ),
        *(
            [
                "## Surrogate against the mechanistic model, on the test patients",
                "",
                "| measure | value |",
                "| --- | --- |",
                *_surrogate_lines(surrogate),
                "",
            ]
            if surrogate
            else []
        ),
        *(
            [
                "## Recovery of the generating parameters (variant A)",
                "",
                "| measure | value |",
                "| --- | --- |",
                *_recovery_lines(recovery),
                "",
            ]
            if recovery
            else []
        ),
        *(_uncertainty_lines(uncertainty) if uncertainty else []),
        "## Definitions",
        "",
        *[f"- {text}" for text in DEFINITIONS],
        *([f"- {text}" for text in SOLVER_DEFINITIONS] if solver or cost else []),
        "",
        "## Structure of the prediction, and what is left out",
        "",
        *[f"- {text}" for text in STRUCTURE],
        "",
        "## What this report does not hold",
        "",
        *[f"- {text}" for text in NOT_PRODUCED],
        "",
    ]
    return "\n".join(lines)
