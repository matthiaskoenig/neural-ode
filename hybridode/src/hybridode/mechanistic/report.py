"""The summary of a fit of variant A in one markdown file, as the report of the variants B to E is."""

from pathlib import Path
from types import SimpleNamespace

from hybridode.mechanistic.strategy import Validation
from hybridode.shared.fit_metrics import FitTables

#: the measures of the test part which the report lists, of the table per kind of `fit_tables`
MEASURES = ("n", "RMSE", "NRMSE", "RMSE_w", "R2", "AIC", "BIC", "GMFE", "AFE")


def _number(value: object) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(_number(value) for value in row) + " |" for row in rows]
    return [*lines, ""]


def write_fit_report(
    path: Path,
    name: str,
    source: str,
    budget: dict[str, float],
    fits: list[SimpleNamespace],
    decisions: list[Validation],
    holds: Validation,
    test: FitTables | None,
) -> Path:
    """Writes the summary of a fit and returns its path.

    Args:
        path: The markdown file to write.
        name: The case, the name of the data file.
        source: `simulated` or `study`.
        budget: Starting points, iterations and the largest accepted ratio of the validation.
        fits: The stage fits of the strategy which holds (`strategy.fit_stages`), in order.
        decisions: The decision of the model validation for each strategy which was fitted.
        holds: The decision which holds (`strategy.choose`).
        test: The tables of the test part, `None` if it was not evaluated (no fit was accepted, or the
            data have no test part).
    """
    lines = [
        f"# Fit of the mechanistic model to {name} ({source})",
        "",
        f"- strategy which holds: `{holds.strategy}`, accepted: {holds.accepted}",
        f"- budget: {budget['starts']:g} starting points, {budget['iterations']:g} iterations of each; "
        f"a fit is accepted if its error on the validation curves is at most {budget['ratio']:g} times "
        "that on the training curves",
        "",
        "## Estimates",
        "",
    ]
    rows = [
        [fit.stage.name, parameter, float(value)]
        for fit in fits
        for parameter, value in zip(fit.objective.names, fit.best, strict=True)
    ]
    lines += _table(["stage", "parameter", "estimate"], rows)
    lines += ["## Model validation", ""]
    lines += _table(
        ["strategy", "RMSE_w training", "RMSE_w validation", "validation points", "ratio", "accepted"],
        [[d.strategy, d.training, d.validation, d.n_validation, d.ratio, d.accepted] for d in decisions],
    )
    lines += ["## Test part", ""]
    if test is None:
        lines += ["Not evaluated: no fit was accepted, or the data have no test part.", ""]
    else:
        lines += _table(
            ["kind", *MEASURES],
            [[row["kind"], *(row.get(measure, "") for measure in MEASURES)] for row in test.kinds],
        )
    path = Path(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
