"""The objective and the measures of the goodness of fit: by hand, and against the apixaban fit."""

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from hybridode.data.fitdata import from_studies
from hybridode.data.studies import StudiesConfig, load_studies, read_studies_config
from hybridode.shared.fit_metrics import agreement, fit_tables, objective, residuals

from .conftest import CONFIGS
from .test_studies import made_up  # noqa: F401  (the fixture of the made-up studies)


@pytest.fixture
def data(made_up: StudiesConfig):  # noqa: F811
    """The made-up studies: curve `fm_D1` with one standard deviation, and curves without any."""
    return from_studies(load_studies(made_up), keep_repeated=True)


def test_residuals_are_normalized_by_the_curve_and_weighted_by_subjects_and_variation(data) -> None:
    prediction = 2 * data.value
    result = residuals(data, prediction)
    # curve fm_D1: values 1 and 2 with one standard deviation of 0.1, which stands in for the missing one;
    # the weight is subjects / points = 6 / 2 times |y| / sd, the residual is divided by the mean 1.5
    np.testing.assert_allclose(result.curve_mean[:2], 1.5)
    np.testing.assert_allclose(result.weight[:2], 3 * np.array([1 / 0.1, 2 / 0.1]))
    np.testing.assert_allclose(
        result.weighted[:2], np.sqrt(result.weight[:2]) * (-np.array([1.0, 2.0])) / 1.5
    )
    # a curve without any standard deviation has the factor 2: 6 / 1 * 2, the residual is divided by 3
    np.testing.assert_allclose(result.weight[2], 6 * 2.0)
    np.testing.assert_allclose(result.weighted[2], math.sqrt(12) * (3.0 - 6.0) / 3.0)


def test_objective_is_half_the_sum_of_squares_of_the_training_curves(data) -> None:
    prediction = 2 * data.value
    assert objective(data, prediction) == pytest.approx(
        0.5 * np.sum(residuals(data, prediction).weighted ** 2)
    )
    assert objective(data, data.value) == 0.0
    assert objective(data, prediction, kinds=("validation",)) == 0.0  # there is none


def test_tables_by_hand(data) -> None:
    prediction = 2 * data.value  # values 1, 2, 3, 5 and 4 for the curve which is left out: here 1, 2, 3, 5
    tables = fit_tables(data, prediction, n_parameters=2)
    (row,) = tables.kinds
    errors = -data.value
    assert row["kind"] == "training" and row["n"] == 5 and row["k"] == 2
    assert row["MSE"] == pytest.approx(np.mean(errors**2)) and row["RMSE"] == pytest.approx(math.sqrt(11))
    assert row["cost"] == pytest.approx(objective(data, prediction))
    # every prediction is twice the measurement: a fold of two, so GMFE and AFE are two, all within 2-fold
    assert row["GMFE"] == pytest.approx(2.0) and row["AFE"] == pytest.approx(2.0)
    assert row["within_2fold"] == 100.0 and row["within_1.5fold"] == 0.0 and row["within_1.25fold"] == 0.0
    assert row["AIC"] == pytest.approx(5 * math.log(11) + 4) and row["BIC"] == pytest.approx(
        5 * math.log(11) + 2 * math.log(5)
    )
    # only one measurement has a standard deviation, 0.1, and its error of 1 is ten of them
    assert row["within_1sd"] == 0.0 and row["within_2sd"] == 0.0
    # the common formula counts the measurements with a known standard deviation only: chi2 = 10**2
    assert row["AIC_sd"] == pytest.approx(100 + 4) and row["BIC_sd"] == pytest.approx(100 + 2 * math.log(1))
    assert tables.observables[0]["median_sd"] == pytest.approx(0.1)
    assert [r["mapping"] for r in tables.mappings] == ["fm_D1", "fm_D10", "fm_R", "fm_late"]
    assert [r["n"] for r in tables.mappings] == [2, 1, 1, 1]
    assert [r["observable"] for r in tables.observables] == ["Cve"]


def test_gmfe_is_the_size_and_afe_the_direction_of_the_fold_error(data) -> None:
    # one prediction half the measurement and one double: the direction cancels, the size does not
    prediction = data.value * np.array([0.5, 2.0, 0.5, 2.0, 0.5])
    (row,) = fit_tables(data, prediction).kinds
    assert row["AFE"] == pytest.approx(2 ** (-1 / 5)) and row["GMFE"] == pytest.approx(2.0)


def test_the_cost_is_that_of_the_training_curves_only(data) -> None:
    import dataclasses

    mixed = dataclasses.replace(data, kinds=("training", "validation"), curve_kind=np.array([0, 1, 0, 1]))
    rows = fit_tables(mixed, 2 * mixed.value).kinds
    assert [r["kind"] for r in rows] == ["training", "validation"]
    assert np.isfinite(rows[0]["cost"]) and np.isnan(rows[1]["cost"])
    assert np.isfinite(rows[1]["AIC"])


def test_agreement_is_the_bias_and_spread_of_the_log_ratio(data) -> None:
    bias, spread = agreement(data, data.value * np.array([1.0, 2.0, 4.0, 1.0, 2.0]))
    ratios = np.log10([1.0, 2.0, 4.0, 1.0, 2.0])
    assert bias == pytest.approx(ratios.mean()) and spread == pytest.approx(ratios.std(ddof=1))


def test_truth_columns_exist_only_where_the_truth_is_known(data, small_panel, small_config) -> None:
    from hybridode.data.fitdata import from_panel

    assert "RMSE_truth" not in fit_tables(data, data.value).kinds[0]
    simulated = from_panel(small_panel, small_config)
    (row,) = fit_tables(simulated, simulated.truth).kinds
    assert row["RMSE_truth"] == 0.0 and row["R2_truth"] == 1.0
    # the error against the data is the noise, which no model goes below
    assert row["RMSE"] > 0


def test_tables_are_written_in_the_format_of_the_fit_report(data, tmp_path: Path) -> None:
    fit_tables(data, 2 * data.value, n_parameters=1).write(tmp_path / "fit")
    tmp_path /= "fit"
    with (tmp_path / "metrics.tsv").open(encoding="utf-8") as file:
        header = file.readline().rstrip("\n").split("\t")
    assert header[:5] == ["kind", "n", "k", "cost", "MSE"] and {p.name for p in tmp_path.iterdir()} == {
        "metrics.tsv",
        "metrics_observables.tsv",
        "metrics_mappings.tsv",
    }


# --- the fit of the apixaban model 0.7.0: needs the local copy of its repository ---

APIXABAN = CONFIGS / "studies" / "apixaban.toml"


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def _same(ours: dict, theirs: dict[str, str], skip: tuple[str, ...]) -> None:
    for column, text in theirs.items():
        if column in skip or column not in ours or not text.strip():
            continue
        assert ours[column] == pytest.approx(float(text), rel=1e-9), column


def test_measures_reproduce_the_tables_of_the_apixaban_fit() -> None:
    """The prediction of the authors, taken through our formulas, gives their tables to the last digits.

    This pins every definition: the weights, the normalizations, the folds and the information criteria.
    """
    config = read_studies_config(APIXABAN)
    path = config.root / config.measurements["PK"]
    if not path.is_file():
        pytest.skip(f"the study data of the apixaban model are not in {config.root}")
    data = from_studies(load_studies(config).select(fit="PK"), keep_repeated=True)
    tables = fit_tables(data, data.published, n_parameters=14)
    directory = path.parent
    skip = ("parameter_set", "kind", "experiment", "mapping", "observable")
    kinds = {row["kind"]: row for row in tables.kinds}
    for theirs in _read(directory / "metrics.tsv"):
        _same(kinds[theirs["kind"]], theirs, skip)
    observables = {(r["kind"], r["observable"]): r for r in tables.observables}
    for theirs in _read(directory / "metrics_observables.tsv"):
        _same(observables[(theirs["kind"], theirs["observable"].strip("[]"))], theirs, skip)
    mappings = {(r["experiment"], r["mapping"], r["kind"]): r for r in tables.mappings}
    rows = _read(directory / "metrics_mappings.tsv")
    assert len(rows) == len(mappings) == 169
    for theirs in rows:
        _same(mappings[(theirs["experiment"], theirs["mapping"], theirs["kind"])], theirs, skip)
