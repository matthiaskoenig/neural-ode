"""The report of a run: the same measures for every model, on the training, validation and test patients.

Every model writes this format, so the surrogates, the hybrid models and the mechanistic reference stand
in one table without conversion. The report is generated from the numbers of the run, with the definitions
printed beside them, and states which parts of the evaluation protocol it does not produce.
"""

from hybridode.data.dataset import SPLITS

#: label, key path in the metrics of an observable, format
ROWS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("RMSE against the data", ("rmse_data",), ".4g"),
    ("RMSE against the data, generating model (noise floor)", ("rmse_data_oracle",), ".4g"),
    ("skill against the generating model, on the data error", ("skill_data",), ".3f"),
    ("RMSE against the truth", ("rmse_truth",), ".4g"),
    ("standard deviation of the truth in the population", ("truth_std",), ".4g"),
    ("normalized RMSE against the truth", ("nrmse_truth",), ".4g"),
    ("R2 against the truth", ("r2_truth",), ".5f"),
    ("MAE against the data", ("mae_data",), ".4g"),
    ("MAE against the truth", ("mae_truth",), ".4g"),
    ("geometric mean fold error", ("fold", "gmfe"), ".3f"),
    ("average fold error", ("fold", "afe"), ".3f"),
    ("share within 1.25-fold", ("fold", "within_1.25"), ".3f"),
    ("share within 1.5-fold", ("fold", "within_1.5"), ".3f"),
    ("share within 2-fold", ("fold", "within_2"), ".3f"),
    ("RMSE of the logarithms", ("fold", "log_rmse"), ".4g"),
    ("normalized absolute error", ("fold", "nae"), ".4g"),
    ("measurements in the fold errors", ("fold", "n"), "d"),
    ("share within 1 standard deviation", ("coverage_1sd",), ".3f"),
    ("share within 2 standard deviations", ("coverage_2sd",), ".3f"),
    ("relative error of the AUC", ("auc_rel_error",), ".4g"),
    ("relative error of Cmax", ("cmax_rel_error",), ".4g"),
    ("error of tmax, in the units of the time", ("tmax_error",), ".4g"),
    ("share of negative predictions", ("negative_share",), ".4g"),
    ("negative log-likelihood per measurement", ("nll",), ".4f"),
)

DEFINITIONS = (
    "RMSE and MAE against the data use the measurements which exist; against the truth, the simulated values "
    "without noise at all sampling times. The noise is a lower bound of the error against the data.",
    "Normalized RMSE is the RMSE against the truth divided by the standard deviation of the simulated values "
    "of the observable in the population (patients and sampling times), the same number for every part of "
    "the split and every model; R2 is one minus its square. The population value comes from a reference "
    "sample of 5000 patients simulated from the data configuration, none of them a patient of the panel.",
    "The skill is `1 - RMSE / RMSE of the generating model`, both against the data: zero is the noise floor, "
    "negative values are the distance to it. The generating model with the true parameters is the reference "
    "until a fitted mechanistic model exists.",
    "Fold errors compare the prediction with the measurement. Only measurements of at least the floor (three "
    "times the additive noise of the observable) count, and a prediction below the floor is raised to it. "
    "The geometric mean fold error is `exp(mean(ln(prediction / measurement)))`, the average fold error "
    "`exp(mean(|ln(prediction / measurement)|))`, the normalized absolute error the mean of "
    "`|prediction - measurement| / measurement`.",
    "The shares within a standard deviation use `sigma = additive + proportional * |prediction|` of the "
    "error model fitted to the training patients (below); under the true error model they are 0.68 and 0.95. "
    "They say nothing about the shape of a profile, because the points of one patient are not independent.",
    "AUC is the trapezoidal area over the sampling window, Cmax the largest value and tmax its time, on the "
    "sampling times, for the prediction and for the truth; the errors are means over the patients, relative "
    "for AUC and Cmax and absolute for tmax. The resolution of tmax is the grid.",
    "The negative log-likelihood per measurement and AIC and BIC use the error model fitted to the training "
    "residuals with the predictions held fixed, for every model the same kind of likelihood whatever the "
    "loss was. The parameter count is the trainable weights plus two parameters of the error model per "
    "observable. The number of data points `n_fit` is the number of measurements; the points of a curve are "
    "correlated, so it overstates the information in the data and the BIC penalty with it. AIC and BIC are "
    "reported and never used to choose.",
)

NOT_PRODUCED = (
    "Not produced: drug before the dose and mass balance, the speed against the mechanistic simulation, "
    "the solver additions, uncertainty and calibration, "
    "visual predictive check and NPDE (they need a population model with random effects).",
)


def _get(metrics: dict, path: tuple[str, ...]) -> float | None:
    for key in path:
        if not isinstance(metrics, dict) or key not in metrics:
            return None
        metrics = metrics[key]
    return metrics


def _cell(value: float | None, spec: str) -> str:
    return "" if value is None else format(value, spec)


def render_report(title: str, header: list[str], splits: dict[str, dict], information: dict) -> str:
    """The markdown report.

    Args:
        title: Title of the report.
        header: Lines about the run (data, network, variant, seeds), in front of the tables.
        splits: The metrics of `panel_metrics` extended by the evaluation, by part of the split.
        information: The criteria of `information.information_criteria` with the fitted error model.
    """
    lines = [f"# {title}", "", *header, ""]
    lines += [
        "The training patients fit the weights, the validation patients chose the setting and the checkpoint,"
        " so both are optimistic; the test patients took part in no decision.",
        "",
    ]
    parts = [part for part in SPLITS if part in splits]
    for name in splits[parts[0]]["observables"]:
        lines += [
            f"## {name}",
            "",
            "| measure | " + " | ".join(parts) + " |",
            "| --- |" + " --- |" * len(parts),
        ]
        for label, path, spec in ROWS:
            values = [_get(splits[part]["observables"][name], path) for part in parts]
            if all(value is None for value in values):
                continue
            lines.append(f"| {label} | " + " | ".join(_cell(value, spec) for value in values) + " |")
        lines.append("")
    lines += [
        "## Information criteria, training patients",
        "",
        "| parameters k | data points n_fit | patients | log-likelihood | AIC | BIC |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| {information['k']} | {information['n_fit']} | {information['n_subjects']} | "
        f"{information['log_likelihood']:.1f} | {information['aic']:.1f} | {information['bic']:.1f} |",
        "",
        "## Definitions",
        "",
        *[f"- {text}" for text in DEFINITIONS],
        "",
        "## What this report does not hold",
        "",
        *[f"- {text}" for text in NOT_PRODUCED],
        "",
    ]
    return "\n".join(lines)
