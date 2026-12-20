"""The figures of time courses show the whole output vector: a row for every observable."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.image import imread

from hybridode.data.config import DataConfig
from hybridode.data.dataset import Panel
from hybridode.data.fitdata import FitData, from_panel
from hybridode.shared.fit_plots import plot_curve_grid, plot_each_mapping, select_runs

KINDS = {"train": "training", "valid": "validation", "test": "test"}
N_OBSERVABLES = 15


@pytest.fixture(scope="module")
def many(many_panel: Panel, many_config: DataConfig) -> FitData:
    """The data of the small case with 15 observables, as apixaban has 15."""
    return from_panel(many_panel, many_config, KINDS)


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
