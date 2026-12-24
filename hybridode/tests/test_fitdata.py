"""The data of a fit: one structure from the simulated patients of a panel and from the studies."""

import numpy as np
import pytest

from hybridode.data.config import ConfigError, DataConfig, read_data_config
from hybridode.data.dataset import Panel
from hybridode.data.fitdata import ALL, ALL_TRAJECTORIES, from_panel, from_studies, panel_points
from hybridode.data.studies import StudiesConfig, load_studies

from .conftest import write_data


def test_panel_data_are_one_curve_per_patient_and_observable(
    small_panel: Panel, small_config: DataConfig
) -> None:
    data = from_panel(small_panel, small_config)
    n_patients, n_times, n_observables = small_panel.y.shape
    assert data.simulated and data.kinds == (ALL,)
    assert len(data.curve_names) == n_patients * n_observables and len(data.runs) == n_patients
    assert len(data) == int(small_panel.mask.sum())
    # the truth is the simulation without noise, and the standard deviation that of the error model
    assert np.all(np.isfinite(data.truth)) and data.has_truth
    additive, proportional = small_config.noise(data.observables)
    k = data.point_observable
    np.testing.assert_allclose(data.sd, additive[k] + proportional[k] * np.abs(data.truth))
    # the dose is continuous, so all patients are one group, and a mapping is an observable of it
    assert data.labels == (ALL_TRAJECTORIES,)
    assert len(data.mappings) == len(data.labels) * n_observables
    assert np.all(data.curve_weight == 1.0) and n_times > 1
    # the dose is set at the start; the parameters are the same for every patient, the fit's and no input
    run = data.runs[0]
    assert set(run.changes) == set(small_config.initial)
    assert not run.inputs and not small_panel.parameter_names


def test_panel_data_take_the_kinds_from_the_split_and_leave_the_rest_out(
    small_panel: Panel, small_config: DataConfig
) -> None:
    data = from_panel(small_panel, small_config, kinds={"train": "training", "valid": "validation"})
    assert data.kinds == ("training", "validation")
    n_train = int((small_panel.split == "train").sum())
    n_valid = int((small_panel.split == "valid").sum())
    assert len(data.runs) == n_train + n_valid  # the test patients are no part of it
    assert data.kind_points("training").sum() == int(small_panel.mask[small_panel.split == "train"].sum())
    assert len(data.of_kinds("training")) == data.kind_points("training").sum()
    assert not data.of_kinds("validation").kind_points("training").any()


def test_missing_measurements_are_no_points(tmp_path) -> None:
    from hybridode.data.dataset import generate_panel

    config = read_data_config(
        write_data(tmp_path, n_subjects=12, times="[0, 30, 60, 120]", missing_fraction=0.4)
    )
    panel = generate_panel(config)
    data = from_panel(panel, config)
    assert 0 < len(data) == int(panel.mask.sum()) < panel.mask.size


def test_study_data_are_one_curve_per_series_and_one_run_per_group(made_up: StudiesConfig) -> None:
    data = from_studies(load_studies(made_up), states=("DOSE",))
    # the group `R` gets doses after the start, which cannot be simulated yet, so its series is left out
    assert data.dropped == ("S1 | fm_R: the group gets doses after the start",) and len(data) == 4
    assert data.mappings == ("fm_D1", "fm_D10", "fm_late") and data.labels == ("S1",)
    assert not data.simulated and not data.has_truth and data.kinds == ("training",)
    # the dose is a state, the others are inputs; `fm_D10` and `fm_late` share a group, so one run
    assert len(data.runs) == 2
    assert data.runs[0].changes == {"DOSE": 1} and set(data.runs[0].inputs) == {"HEIGHT", "BW"}
    assert data.curve_run[1] == data.curve_run[2]
    # the weight of a curve is the number of subjects, the prediction of the authors is kept
    assert list(data.curve_weight) == [6, 6, 6]
    np.testing.assert_allclose(data.published, 2 * data.value)
    assert data.sd[0] == 0.1 and np.isnan(data.sd[1])


def test_repeated_groups_can_be_kept(made_up: StudiesConfig) -> None:
    data = from_studies(load_studies(made_up), keep_repeated=True)
    assert not data.dropped and len(data) == 5 and "fm_R" in data.mappings


def test_unknown_parameters_of_the_fit_are_a_configuration_error(tmp_path) -> None:
    path = write_data(tmp_path)
    path.write_text(path.read_text() + "\n[parameters.Bad]\nlower = 2.0\nupper = 1.0\n")
    with pytest.raises(ConfigError, match="lower must be below upper"):
        read_data_config(path)
    path.write_text(path.read_text().replace("lower = 2.0", "lower = 0.5\nstart = 9.0"))
    with pytest.raises(ConfigError, match="start must be between"):
        read_data_config(path)


def test_fit_parameters_are_read(small_config: DataConfig) -> None:
    assert set(small_config.fit_parameters) == {"ka", "CL", "Vplasma", "Emax", "EC50"}
    assert small_config.fit_parameters["Emax"].log and small_config.fit_parameters["Emax"].start == 2.5


def test_panel_points_follow_the_order_of_the_points_of_the_fit_data(
    small_panel: Panel, small_config: DataConfig
) -> None:
    kinds = {"train": "training", "valid": "validation", "test": "test"}
    data = from_panel(small_panel, small_config, kinds)
    assert data.kinds == ("training", "validation", "test")
    np.testing.assert_array_equal(panel_points(small_panel, small_panel.y, kinds), data.value)
    only = from_panel(small_panel, small_config, {"test": "test"})
    np.testing.assert_array_equal(panel_points(small_panel, small_panel.y, {"test": "test"}), only.value)


def test_the_mechanistic_model_and_the_networks_see_the_same_patients_per_part(
    small_panel: Panel, small_config: DataConfig
) -> None:
    """A is fitted on `FitData`, the networks on the `Panel`: the parts hold the same patients."""
    kinds = {"train": "training", "valid": "validation", "test": "test"}
    data = from_panel(small_panel, small_config, kinds)
    n_obs = len(small_panel.y_names)
    for part, kind in kinds.items():
        k = data.kinds.index(kind)
        assert int(np.sum(data.curve_kind == k)) == n_obs * len(small_panel.subset(part).x)
        assert len(small_panel.subset(part).x) > 0


def test_a_run_of_the_fit_data_carries_the_input_vector_of_its_patient(tmp_path) -> None:
    """A gets the initial values and varying parameters as model inputs, D and E as `Panel.x`: the same."""
    from hybridode.data.dataset import generate_panel

    config = read_data_config(
        write_data(tmp_path, n_subjects=12, times="[0, 30, 60, 120]", vary_parameters="true")
    )
    panel = generate_panel(config)
    assert panel.initial_names == tuple(config.initial)
    assert panel.parameter_names == tuple(config.parameters) and not config.fit_parameters
    data = from_panel(panel, config)
    for run, row in zip(data.runs, panel.x, strict=True):
        values = dict(zip(panel.x_names, row, strict=True))
        assert tuple(run.changes) == panel.initial_names and tuple(run.inputs) == panel.parameter_names
        for name, value in {**run.changes, **run.inputs}.items():
            assert value == values[name]
    # with the split, the runs of each part are the input vectors of the patients of that part
    kinds = {"train": "training", "valid": "validation", "test": "test"}
    parted = from_panel(panel, config, kinds)
    runs = sorted((*r.changes.values(), *r.inputs.values()) for r in parted.runs)
    assert runs == sorted(tuple(float(value) for value in row) for row in panel.x)


def test_the_levels_of_a_choice_of_the_initial_values_are_the_groups(tmp_path) -> None:
    """The levels of a choice (the oral dose of apixaban) are the groups, a mapping per observable."""
    from hybridode.data.dataset import generate_panel

    path = write_data(tmp_path, n_subjects=12, times="[0, 30, 60]")
    text = path.read_text().replace(
        'distribution = "loguniform"\nlow = 1.0\nhigh = 50.0',
        'distribution = "choice"\nvalues = [5.0, 10.0, 20.0]',
    )
    assert "choice" in text
    path.write_text(text)
    config = read_data_config(path)
    data = from_panel(generate_panel(config), config)
    assert data.labels == ("Agut 5", "Agut 10", "Agut 20")
    assert len(data.mappings) == 3 * len(data.observables)
    levels = {float(run.changes["Agut"]) for run in data.runs}
    assert levels == {5.0, 10.0, 20.0}
    # every patient is in the group of its dose
    for run, group in zip(
        data.runs, data.mapping_label[data.curve_mapping[:: len(data.observables)]], strict=True
    ):
        assert data.labels[group] == f"Agut {run.changes['Agut']:g}"


def test_the_regime_noise_free_has_no_noise_in_the_fit_data(tmp_path) -> None:
    from hybridode.data.dataset import generate_panel

    config = read_data_config(
        write_data(
            tmp_path, regime='"noise_free"', n_subjects=12, times="[0, 30, 60, 120]", missing_fraction=0.4
        )
    )
    data = from_panel(generate_panel(config), config)
    # no value is dropped although `missing_fraction` is set, and the measurements are the truth
    assert len(data) == 12 * 4 * 4
    np.testing.assert_array_equal(data.value, data.truth)
    assert not data.sd.any()
