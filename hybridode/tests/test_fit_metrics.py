"""The measures of the goodness of fit (by hand, and against the apixaban fit) and the curve figures."""

import csv
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.image import imread

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.data.fitdata import FitData, from_studies, from_synthetic, objective, residuals
from hybridode.data.studies import StudiesConfig, load_studies, read_studies_config
from hybridode.evaluation.fit_metrics import agreement, fit_tables
from hybridode.evaluation.fit_plots import (
    plot_curve_grid,
    plot_each_mapping,
    plot_time_courses,
    runs_with_most_observables,
    select_runs,
)

from .conftest import CONFIGS


@pytest.fixture
def data(made_up: StudiesConfig):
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


def test_truth_columns_exist_only_where_the_truth_is_known(data, small_synthetic, small_config) -> None:
    from hybridode.data.fitdata import from_synthetic

    assert "RMSE_truth" not in fit_tables(data, data.value).kinds[0]
    simulated = from_synthetic(small_synthetic, small_config)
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

APIXABAN = CONFIGS / "apixaban.toml"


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


KINDS = {"train": "training", "valid": "validation", "test": "test"}
N_OBSERVABLES = 15


@pytest.fixture(scope="module")
def many(many_synthetic: SyntheticData, many_config: DataConfig) -> FitData:
    """The data of the small case with 15 observables, as apixaban has 15."""
    return from_synthetic(many_synthetic, many_config, KINDS)


def test_the_curve_figure_has_a_row_for_every_observable(
    many: FitData, drawn: dict[str, Figure], tmp_path: Path
) -> None:
    runs = select_runs(many, 3, "test")
    plot_curve_grid(tmp_path / "curves.png", many, np.asarray(many.value), runs, "t")
    figure = drawn["curves.png"]
    first_column = [axis for axis in figure.axes if axis.get_subplotspec().colspan.start == 0]
    assert [axis.get_ylabel() for axis in first_column] == list(many.observables)
    assert len(first_column) == N_OBSERVABLES and len(figure.axes) == N_OBSERVABLES * len(runs)
    drawn = [axis for axis in figure.axes if axis.lines or axis.collections]
    assert len(drawn) == len(figure.axes)


def test_the_number_of_patients_is_chosen_and_the_number_of_observables_is_not(many: FitData) -> None:
    for n in (1, 2, 5):
        assert len(select_runs(many, n, "test")) == n
    few = select_runs(many, 10_000, "test")
    assert len(few) == len(np.unique(many.curve_run[many.curve_kind == many.kinds.index("test")]))
    # the columns are spread over the dose, not the first ones
    doses = [next(iter(many.runs[r].changes.values())) for r in select_runs(many, 4, "test")]
    assert doses == sorted(doses)


def test_a_run_without_a_curve_of_an_observable_leaves_the_cell_empty(
    many: FitData, drawn: dict[str, Figure], tmp_path: Path
) -> None:
    run = int(select_runs(many, 1, "test")[0])
    keep = ~((many.curve_run == run) & (many.curve_observable == 3))
    curves = np.flatnonzero(keep)
    point_keep = np.isin(many.curve, curves)
    renumber = np.full(len(keep), -1)
    renumber[curves] = np.arange(len(curves))
    cut = dataclasses.replace(
        many,
        curve_names=tuple(np.asarray(many.curve_names)[curves]),
        curve_run=many.curve_run[curves],
        curve_observable=many.curve_observable[curves],
        curve_mapping=many.curve_mapping[curves],
        curve_kind=many.curve_kind[curves],
        curve_weight=many.curve_weight[curves],
        curve=renumber[many.curve[point_keep]],
        time=many.time[point_keep],
        value=many.value[point_keep],
        sd=many.sd[point_keep],
        truth=many.truth[point_keep],
        published=many.published[point_keep],
    )
    plot_curve_grid(tmp_path / "c.png", cut, np.asarray(cut.value), np.asarray([run]), "t")
    figure = drawn["c.png"]
    empty = [axis.get_ylabel() for axis in figure.axes if not (axis.lines or axis.collections)]
    assert empty == [many.observables[3]]


def test_one_figure_is_written_per_mapping(many: FitData, tmp_path: Path, drawn: dict[str, Figure]) -> None:
    count = plot_each_mapping(tmp_path, many, np.asarray(many.value))
    files = sorted(tmp_path.glob("*.png"))
    assert count == len(files) == len(set(many.curve_mapping)) == len(many.mappings)
    assert imread(files[0]).shape[0] > 100 and files[0].name.startswith("000-")
    for number, mapping in enumerate(many.mappings):
        curves = np.flatnonzero(many.curve_mapping == number)
        label = many.labels[int(many.mapping_label[number])]
        (axis,) = drawn[next(f.name for f in files if f.name.startswith(f"{number:03d}-"))].axes
        # the dose group or study and the mapping are in the title, and every curve of it is in the axis
        assert label in axis.get_title() and mapping in axis.get_title()
        assert f"({len(curves)} curves)" in axis.get_title()
        assert len([line for line in axis.lines if line.get_linewidth() == 1.8]) == len(curves)


def test_the_curve_figure_of_fifty_six_observables_is_on_three_pages(
    full_synthetic: SyntheticData, full_config: DataConfig, drawn: dict[str, Figure], tmp_path: Path
) -> None:
    data = from_synthetic(full_synthetic, full_config, KINDS)
    plot_curve_grid(tmp_path / "curves.png", data, np.asarray(data.value), select_runs(data, 2, "test"), "t")
    pages = [drawn[name] for name in ("curves.png", "curves-02.png", "curves-03.png")]
    assert "curves-04.png" not in drawn
    labels = [
        axis.get_ylabel()
        for figure in pages
        for axis in figure.axes
        if axis.get_subplotspec().colspan.start == 0
    ]
    assert labels == list(data.observables) and len(labels) == 56
    assert [len(figure.axes) for figure in pages] == [40, 40, 32]


def _points(axis) -> list[np.ndarray]:
    """The measurements of a panel, one array of `(time, value)` per curve."""
    return [np.asarray(c.get_offsets()) for c in axis.collections if isinstance(c, PathCollection)]


def test_the_time_courses_have_a_panel_per_patient_with_every_observable(
    small_synthetic: SyntheticData, small_config: DataConfig, drawn: dict[str, Figure], tmp_path: Path
) -> None:
    train = small_synthetic.subset("train")
    data = from_synthetic(train, small_config)
    runs = select_runs(data, 3)
    plot_time_courses(tmp_path / "raw.png", data, runs, "t", normalize=False)
    plot_time_courses(tmp_path / "scaled.png", data, runs, "t")
    assert len(drawn["raw.png"].axes) == len(drawn["scaled.png"].axes) == 3
    assert not train.mask[runs].all(), "the patients have missing measurements"
    for run, raw, scaled in zip(runs, drawn["raw.png"].axes, drawn["scaled.png"].axes, strict=True):
        assert [line.get_label() for line in raw.lines] == list(train.y_names)
        for k, (line, points) in enumerate(zip(raw.lines, _points(raw), strict=True)):
            # a missing measurement is no point, the line is the truth and not the measurement
            there = train.mask[run, :, k]
            np.testing.assert_allclose(points, np.stack([train.times, train.y[run, :, k]], axis=1)[there])
            np.testing.assert_allclose(line.get_ydata(), train.y_clean[run, there, k])
            # every observable has its maximum in this patient as the unit, which the legend names
            largest = train.y_clean[run, there, k].max()
            assert scaled.lines[k].get_ydata().max() == pytest.approx(1.0)
            assert scaled.lines[k].get_label() == f"{train.y_names[k]} (max {largest:.3g})"
            np.testing.assert_allclose(_points(scaled)[k][:, 1], points[:, 1] / largest)
        # an observable has the same colour in every panel
        assert [line.get_color() for line in raw.lines] == [
            line.get_color() for line in drawn["raw.png"].axes[0].lines
        ]


def test_the_title_of_a_time_course_names_the_inputs_of_the_patient(
    small_synthetic: SyntheticData, small_config: DataConfig, drawn: dict[str, Figure], tmp_path: Path
) -> None:
    data = from_synthetic(small_synthetic, small_config)
    run = data.runs[0]
    varied = dataclasses.replace(run, inputs={"ka": 0.0123, "CL": 0.456})
    data = dataclasses.replace(data, runs=(varied, *data.runs[1:]))
    plot_time_courses(tmp_path / "t.png", data, np.asarray([0]), "t")
    title = drawn["t.png"].axes[0].get_title(loc="left")
    assert f"Agut {run.changes['Agut']:.3g}" in title and "ka 0.0123, CL 0.456" in title


def test_the_time_courses_of_many_observables_go_to_pages(
    many: FitData, drawn: dict[str, Figure], tmp_path: Path
) -> None:
    plot_time_courses(tmp_path / "t.png", many, select_runs(many, 2, "test"), "t", normalize=False)
    assert sorted(drawn) == ["t-02.png", "t-03.png", "t.png"]
    names = [
        line.get_label() for name in ("t.png", "t-02.png", "t-03.png") for line in drawn[name].axes[0].lines
    ]
    assert names == list(many.observables)


def test_the_time_courses_of_studies_show_what_was_measured(
    made_up: StudiesConfig, drawn: dict[str, Figure], tmp_path: Path
) -> None:
    data = from_studies(load_studies(made_up), states=["DOSE"], keep_repeated=True)
    run = int(data.curve_run[data.curve_names.index("S1 | fm_D1")])
    plot_time_courses(tmp_path / "t.png", data, np.asarray([run]), "t")
    (axis,) = drawn["t.png"].axes
    assert axis.get_title(loc="left").startswith("S1\n") and "DOSE 1" in axis.get_title(loc="left")
    # no truth is known: the thin dashed line joins the measurements themselves
    curve = data.curve == data.curve_names.index("S1 | fm_D1")
    largest = data.value[np.isin(data.curve, np.flatnonzero(data.curve_run == run))].max()
    np.testing.assert_allclose(_points(axis)[0][:, 1], data.value[curve] / largest)
    lines = [line for line in axis.lines if line.get_linestyle() == "--"]
    np.testing.assert_allclose(lines[0].get_ydata(), data.value[curve] / largest)
    assert "joins the measurements" in drawn["t.png"].get_suptitle()
    # only the first of the two points has a standard deviation, 0.1, and so an error bar
    bars = next(c for c in axis.collections if isinstance(c, LineCollection)).get_segments()
    lengths = [np.ptp(np.asarray(bar)[:, 1]) for bar in bars]
    assert lengths == pytest.approx([0.2 / largest, 0.0])


def test_the_groups_with_the_most_observables_come_first_from_different_studies(data) -> None:
    # run 0 has two observables and run 1 one, both of the first study; run 2 has one, of the second
    data = dataclasses.replace(
        data,
        observables=("Cve", "E"),
        labels=("S1", "S2"),
        mapping_label=np.array([0, 0, 0, 1]),
        curve_run=np.array([0, 0, 1, 2]),
        curve_observable=np.array([0, 1, 0, 0]),
    )
    assert runs_with_most_observables(data, 3).tolist() == [0, 2, 1]
    assert runs_with_most_observables(data, 2).tolist() == [0, 2]
    assert len(runs_with_most_observables(data, 10)) == 3
