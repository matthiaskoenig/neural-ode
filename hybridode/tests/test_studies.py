"""Study data: the join of measurements and groups on a small made-up data set, and the apixaban data."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from sbml2jax.model import JaxModel, Segment

from hybridode.data.config import ConfigError, read_data_config
from hybridode.data.studies import (
    STUDIES_ENV,
    Group,
    StudiesConfig,
    load_studies,
    read_groups,
    read_studies_config,
    resolve_group,
)

from .conftest import CONFIGS

HEADER = [
    *("experiment", "mapping", "x", "DV", "PRED", "DV_SD", "N", "observable", "kind"),
    *("tissue", "route", "application_form", "dosing", "fasting", "health", "coadministration"),
]
CONFIG = """
name = "made-up"
[source]
root = "{root}"
experiments = "simulations"
[source.measurements]
PK = "pk.tsv"
[columns]
study = "experiment"
series = "mapping"
time = "x"
value = "DV"
prediction = "PRED"
sd = "DV_SD"
n = "N"
observable = "observable"
kind = "kind"
metadata = ["dosing", "health"]
[units]
HEIGHT = "centimeter"
[groups.S1]
fm_late = "D10"
"""


def _row(series: str, time: float, value: float, sd: str = "", dosing: str = "SINGLE") -> list[str]:
    fields = {
        "experiment": "S1",
        "mapping": series,
        "x": time,
        "DV": value,
        "PRED": value * 2,
        "DV_SD": sd,
        "N": 6,
    }
    fields |= {"observable": "[Cve]", "kind": "training", "tissue": "PLASMA", "route": "PO"}
    fields |= {"application_form": "TABLET", "dosing": dosing, "fasting": "FASTED", "health": "HEALTHY"}
    fields |= {"coadministration": "NONE"}
    return [str(fields[name]) for name in HEADER]


def _simulation(initial: dict, changes: list | None = None, shift: float = 0.0) -> dict:
    return {
        "type": "Simulation",
        "time_unit": "hr",
        "start": 0.0,
        "end": 48,
        "preinit_changes": {name: {"value": value, "unit": unit} for name, (value, unit) in initial.items()},
        "changes": changes or [],
        "time_shift": shift,
    }


@pytest.fixture
def made_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StudiesConfig:
    """Two studies' worth of files: groups `D1`, `D10` and a repeated `R`, measured in series."""
    monkeypatch.delenv(STUDIES_ENV, raising=False)
    rows = [
        _row("fm_D1", 30, 1.0, sd="0.1"),
        _row("fm_D1", 60, 2.0),
        _row("fm_D10", 30, 3.0),
        _row("fm_R", 60, 4.0, dosing="MULTIPLE"),
        _row("fm_late", 90, 5.0),
    ]
    lines = ["\t".join(HEADER), *("\t".join(row) for row in rows)]
    (tmp_path / "pk.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "simulations" / "S1").mkdir(parents=True)
    repeated = [{"times": [12, 24], "values": {"DOSE": "DOSE + 5.0"}}]
    simulations = {
        "D1": _simulation({"DOSE": (1, "milligram"), "HEIGHT": (1.8, "meter"), "BW": (70, "kilogram")}),
        "D10": _simulation({"DOSE": (10, "milligram")}),
        "R": _simulation({"DOSE": (5, "milligram")}, repeated, shift=-24),
        "scan": {"type": "Scan"},
    }
    document = {"experiment_id": "S1", "simulations": simulations}
    (tmp_path / "simulations" / "S1" / "S1.json").write_text(json.dumps(document), encoding="utf-8")
    path = tmp_path / "studies.toml"
    path.write_text(CONFIG.format(root=tmp_path.as_posix()), encoding="utf-8")
    return read_studies_config(path)


def test_loader_joins_measurements_and_groups(made_up: StudiesConfig) -> None:
    data = load_studies(made_up)
    assert len(data) == 5
    assert data.series() == [("S1", "fm_D1"), ("S1", "fm_D10"), ("S1", "fm_R"), ("S1", "fm_late")]
    # `D1` is not found in `fm_D10`; the table decides for `fm_late`; scans are no groups
    assert list(data.columns["group"]) == ["D1", "D1", "D10", "R", "D10"]
    assert set(data.groups) == {("S1", "D1"), ("S1", "D10"), ("S1", "R")}
    assert list(data.columns["observable"]) == ["Cve"] * 5
    assert data.columns["sd"][0] == 0.1 and np.isnan(data.columns["sd"][1])
    assert data.columns["n"][0] == 6 and data.columns["fit"][0] == "PK"
    assert data.group_of(0) is data.groups[("S1", "D1")]


def test_group_conditions_are_in_model_units_and_minutes(made_up: StudiesConfig) -> None:
    groups = load_studies(made_up).groups
    single, repeated = groups[("S1", "D1")], groups[("S1", "R")]
    assert single.initial == {"DOSE": 1, "HEIGHT": pytest.approx(180.0), "BW": 70}  # meter to centimeter
    assert single.end == 48 * 60 and not single.repeated
    assert [(d.time, d.target, d.amount, d.add) for d in repeated.doses] == [
        (720.0, "DOSE", 5.0, True),
        (1440.0, "DOSE", 5.0, True),
    ]
    assert repeated.repeated and repeated.time_shift == -24 * 60


def test_select_filters_by_columns(made_up: StudiesConfig) -> None:
    data = load_studies(made_up)
    assert len(data.select(dosing="SINGLE")) == 4
    assert len(data.select(dosing="SINGLE", group=("D1", "D10"))) == 4
    assert len(data.select(dosing="MULTIPLE", kind="validation")) == 0
    assert data.select(group="R").groups is data.groups
    with pytest.raises(KeyError, match="no column"):
        data.select(colour="red")


def test_group_is_found_by_name() -> None:
    groups = ["API10", "API10_CYC100", "API10x2", "D1", "D10", "apixaban_API5_sim"]
    assert resolve_group("S", "fm_apixaban_D1", groups, {}) == "D1"
    assert resolve_group("S", "fm_apixaban_D10", groups, {}) == "D10"
    # the longest name, also where the series has a double underscore
    assert resolve_group("S", "fm_api__API10__CYC100", groups, {}) == "API10_CYC100"
    assert resolve_group("S", "fm_API10_A", groups, {}) == "API10"
    assert resolve_group("S", "fm_API10x2_INR", groups, {}) == "API10x2"
    assert resolve_group("S", "fm_apixaban_apixaban_API5", groups, {}) == "apixaban_API5_sim"
    # the table decides first; a study with one group needs no name
    assert resolve_group("S", "fm_D1", groups, {"S": {"fm_D1": "D10"}}) == "D10"
    assert resolve_group("S", "anything", ["only"], {}) == "only"


def test_group_which_is_not_found_is_an_error() -> None:
    with pytest.raises(ConfigError, match="no group fits"):
        resolve_group("S", "fm_other", ["D1", "D10"], {})
    with pytest.raises(ConfigError, match="does not exist"):
        resolve_group("S", "fm_other", ["D1", "D10"], {"S": {"fm_other": "D5"}})
    with pytest.raises(ConfigError, match="equally well"):
        resolve_group("S", "fm_D1_D2", ["D1", "D2"], {})


def test_unknown_units_and_expressions_are_errors(made_up: StudiesConfig, tmp_path: Path) -> None:
    path = tmp_path / "simulations" / "S1" / "S1.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    simulations = document["simulations"]

    def fails(match: str, **changes: object) -> None:
        document["simulations"] = {"X": {**simulations["D1"], **changes}}
        path.write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(ConfigError, match=match):
            read_groups(path, made_up)

    fails("time unit", time_unit="fortnight")
    fails("unit 'stone'", preinit_changes={"HEIGHT": {"value": 1, "unit": "stone"}})
    fails("not supported", changes=[{"times": [1], "values": {"DOSE": "2 * DOSE"}}])
    fails("expression of DOSE", changes=[{"times": [1], "values": {"BW": "DOSE + 1"}}])


def test_missing_files_and_columns_are_errors(made_up: StudiesConfig, tmp_path: Path) -> None:
    (tmp_path / "pk.tsv").write_text("experiment\tmapping\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing columns"):
        load_studies(made_up)
    (tmp_path / "pk.tsv").unlink()
    with pytest.raises(ConfigError, match="does not exist"):
        load_studies(made_up)


@pytest.mark.usefixtures("made_up")
def test_root_is_relative_to_the_file_and_can_be_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "relative.toml"
    path.write_text(
        (tmp_path / "studies.toml").read_text().replace(tmp_path.as_posix(), "."), encoding="utf-8"
    )
    assert read_studies_config(path).root == tmp_path.resolve()
    monkeypatch.setenv(STUDIES_ENV, str(tmp_path / "elsewhere"))
    assert read_studies_config(path).root == tmp_path / "elsewhere"


# --- the apixaban data: needs the local copy of the model repository, see configs/studies/apixaban.toml ---

APIXABAN = CONFIGS / "studies" / "apixaban.toml"


@pytest.fixture(scope="module")
def apixaban():
    config = read_studies_config(APIXABAN)
    if not (config.root / config.measurements["PK"]).is_file():
        pytest.skip(f"the study data of the apixaban model are not in {config.root}")
    return load_studies(config)


def test_apixaban_data_are_complete(apixaban) -> None:
    assert len(apixaban) == 1798 + 1155
    assert len(apixaban.series()) == 287
    assert len({study for study, _ in apixaban.groups}) == 35 and len(apixaban.groups) == 116
    # every study with repeated doses is loaded with the times and amounts of its doses
    assert sum(group.repeated for group in apixaban.groups.values()) == 12
    assert set(apixaban.columns["kind"]) == {"training", "validation", "outlier"}
    assert "Cve_api" in set(apixaban.columns["observable"])
    assert np.all(apixaban.columns["time"] >= 0)


def _simulate_group(model: JaxModel, group: Group, times: np.ndarray) -> np.ndarray:
    """The outputs of a group without further doses at `times` of the model [min]."""
    module = model.module
    inputs = {name: value for name, value in group.initial.items() if name not in module.STATES}
    states = {name: value for name, value in group.initial.items() if name in module.STATES}
    ts = np.unique(np.concatenate([[group.start], times]))
    ys = model.with_inputs(inputs).simulate(ts, [Segment(end=float(ts[-1]), changes=states)])
    return np.asarray(ys)[np.searchsorted(ts, times)]


#: groups of different kinds: tablet and solution, intravenous, renal impairment, coagulation
SAMPLE_GROUPS = (
    ("Frost2013", "D5"),
    ("Frost2013", "D2_5"),
    ("Frost2021", "group5"),
    ("Chang2016", "severe"),
    ("Wang2016", "esrd_P1"),
    ("Frost2018", "API10_japanese"),
)
ALL_GROUPS_ENV = "HYBRIDODE_ALL_GROUPS"


def test_simulated_groups_equal_the_prediction_of_the_apixaban_repository(apixaban) -> None:
    """The conditions of a group and the assignment of its series are right if the simulation of the
    model gives the prediction which the repository of the model made for the same series.

    Groups with further doses wait for additive doses in `sbml2jax`. Set `HYBRIDODE_ALL_GROUPS` to check
    every other group (10 minutes), by default a sample.
    """
    model = JaxModel.from_sbml(read_data_config(CONFIGS / "data" / "apixaban.toml").model.sbml_path())
    columns = apixaban.columns
    groups = [key for key, group in apixaban.groups.items() if not group.repeated]
    if not os.environ.get(ALL_GROUPS_ENV):
        groups = [key for key in SAMPLE_GROUPS if key in groups]
        assert len(groups) == len(SAMPLE_GROUPS)
    for study, name in groups:
        group = apixaban.groups[(study, name)]
        assert group.time_shift == 0
        rows = np.flatnonzero((columns["study"] == study) & (columns["group"] == name))
        if not len(rows):
            continue
        simulated = _simulate_group(model, group, columns["time"][rows])
        for series, observable in sorted(
            set(zip(columns["series"][rows], columns["observable"][rows], strict=True))
        ):
            hit = (columns["series"][rows] == series) & (columns["observable"][rows] == observable)
            prediction = columns["prediction"][rows][hit]
            result = simulated[hit, model.module.OUTPUTS.index(observable)]
            deviation = np.max(np.abs(result - prediction)) / np.max(np.abs(prediction))
            assert deviation < 1e-4, (study, name, series, observable, deviation)
