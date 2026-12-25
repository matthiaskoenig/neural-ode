"""The report of a run: the same measures for every model, on the training, validation and test patients.

Every model writes this format, so the surrogates, the hybrid models and the mechanistic reference stand
in one table without conversion. The report is generated from the numbers of the run, with the definitions
printed beside them, and states which parts of the evaluation protocol it does not produce.
"""

from hybridode.data.dataset import SPLITS
from hybridode.evaluation.protocol import DOMAINS, Metric, Protocol, default_protocol


def rows(protocol: Protocol, noise_free: bool = False, scope: str = "observable") -> tuple[Metric, ...]:
    """The rows of the evaluation matrix of the protocol which apply (`Protocol.rows`)."""
    return protocol.rows(noise_free, scope)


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

#: the column `reference / domain` of every table: what the prediction is compared with, and where in time
DOMAIN_LEGEND = (
    "Layer 1 covers pharmacometrics, layer 2 predictive accuracy and uncertainty, layer 3 system and model "
    "diagnostics. The column `reference / domain` names what the prediction is compared with and where it "
    "is evaluated: " + ", ".join(f"`{key}` {text}" for key, text in DOMAINS.items()) + ". Identical "
    "noise-free results are shown once. Skill is undefined for baseline RMSE at or below 1e-12."
)

DEFINITIONS = (
    DOMAIN_LEGEND,
    "The error between the sampling times is the RMSE against the truth on a dense grid inside the window: "
    "every gap of the sampling grid is split into the parts of `[layer2] dense_subdivisions` and only the "
    "new interior points count. It says what a model does where no measurement holds it.",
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
    "`|prediction - measurement| / measurement`. The fold errors of the tables of the fit "
    "(`metrics.tsv` and its two companions) are filtered differently on purpose: there every point with a "
    "positive measurement and a positive prediction counts, without a floor and without clipping, as the "
    "published fit of the mechanistic model reports them. The two numbers are therefore not the same where "
    "measurements lie below the floor.",
    "The shares within a standard deviation use `sigma = additive + proportional * |prediction|` of the "
    "error model fitted to the training patients (below); under the true error model they are 0.68 and 0.95. "
    "They say nothing about the shape of a profile, because the points of one patient are not independent.",
)

PK_DEFINITION = (
    "AUC is the trapezoidal area over the sampling window, Cmax the largest value and tmax its time, on the "
    "sampling times, for the prediction and for the truth; the errors are means over the patients, relative "
    "for AUC and Cmax and absolute for tmax. The resolution of tmax is the grid.",
)

INFORMATION_DEFINITION = (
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


def definitions(fixed: bool, cycles: bool) -> tuple[str, ...]:
    """Describe only the applicable curve endpoints and parameter estimates."""
    curve = (
        (
            "Interior peaks require 5% prominence relative to the true range and two samples separation. "
            "Plateaus use their middle sample rounded down. Periods require at least two peaks. "
            "The phase lag pairs each cycle of the leading observable of the data file with the first peak "
            "of the following one before the next cycle begins. The invariant is the sum of the terms the "
            "data file states; its drift and its deviation compare it with its predicted and with its true "
            "initial value, respectively. "
            "Median absolute errors over time are summarized across valid trajectories. "
            "Maxima include every valid time point.",
        )
        if cycles
        else PK_DEFINITION
    )
    if fixed:
        return (
            DOMAIN_LEGEND,
            "The reference uses the generating parameters and configured measurement noise. "
            "Deterministic observations have no predictive interval.",
            *curve,
        )
    return (*DEFINITIONS, *curve, *INFORMATION_DEFINITION)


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
    "Not applicable by the specification: the visual predictive check and NPDE, "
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


def _system_table(
    splits: dict[str, dict], parts: list[str], heads: list[str], protocol: Protocol, noise_free: bool
) -> list[str]:
    """The table of the measures of the system as a whole, empty where the system states none."""
    body = []
    for metric in rows(protocol, noise_free, scope="system"):
        values = [_get(splits[part].get("system", {}), metric.path) for part in parts]
        if all(_empty(value) for value in values):
            continue
        body.append(
            f"| {metric.layer} | {metric.label} | {metric.cell} | "
            + " | ".join(_cell(value, metric.format) for value in values)
            + " |"
        )
    if not body:
        return []
    return [
        "## The system as a whole",
        "",
        "| layer | measure | reference / domain | " + " | ".join(heads) + " |",
        "| --- | --- | --- |" + " --- |" * len(parts),
        *body,
        "",
    ]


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
    noise_free = bool(information.get("noise_free"))
    fixed = "model_parameters" in information and "k" not in information
    cycles = any("period_valid" in entries for entries in next(iter(splits.values()))["observables"].values())
    lines += (
        ["The reference uses known parameters on every split.", ""]
        if fixed
        else [
            "Training estimates the weights and validation selects the setting and checkpoint,"
            " so both are optimistic; the test patients took part in no decision.",
            "",
        ]
    )
    parts = [part for part in SPLITS if part in splits]
    heads = [f"{part} (optimistic)" if splits[part].get("optimistic") else part for part in parts]
    for name in splits[parts[0]]["observables"]:
        lines += [
            f"## {name}",
            "",
            "| layer | measure | reference / domain | " + " | ".join(heads) + " |",
            "| --- | --- | --- |" + " --- |" * len(parts),
        ]
        for metric in rows(protocol, noise_free):
            values = [_get(splits[part]["observables"][name], metric.path) for part in parts]
            if all(_empty(value) for value in values):
                continue
            lines.append(
                f"| {metric.layer} | {metric.label} | {metric.cell} | "
                + " | ".join(_cell(value, metric.format) for value in values)
                + " |"
            )
        lines.append("")
    lines += _system_table(splits, parts, heads, protocol, noise_free)
    if "k" in information:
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
        ]
    lines += [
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
        *[f"- {text}" for text in definitions(fixed, cycles)],
        *([f"- {text}" for text in SOLVER_DEFINITIONS] if solver or cost else []),
        "",
        "## Structure of the prediction, and what is left out",
        "",
        *[f"- {text}" for text in (STRUCTURE[:1] if fixed else STRUCTURE)],
        "",
        "## What this report does not hold",
        "",
        *[f"- {text}" for text in NOT_PRODUCED],
        "",
    ]
    return "\n".join(lines)
