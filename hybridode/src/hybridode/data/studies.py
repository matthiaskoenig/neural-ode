"""Measurements of studies and the conditions of their groups, from files of a model repository.

A study measures groups of subjects (groups) which got a dose under given
conditions. The loader joins two kinds of files, described by the table `[studies]` of the data file of the
case (`configs/apixaban.toml`, read for `regime = "studies"`):

- a table of measurements (one row per point: series, time, value, standard
  deviation, number of subjects, metadata), already in the units of the model;
- one JSON file per study with the groups: the values which are set in the model
  before the simulation (dose, body weight, baselines), further doses at later
  times, and the shift between the time of the model and the time of the data.

Every series of the measurements belongs to exactly one group, found by its name
or by the table `[groups]` of the configuration. Nothing here is specific to a
substance. The data are read from a local copy of the repository of the model
and are never part of this repository.
"""

import json
import os
import re
import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hybridode.data.config import ConfigError

#: environment variable which replaces `root` of the configuration
STUDIES_ENV = "HYBRIDODE_STUDIES"
#: the columns of the measurement table which the loader needs, by their role
COLUMN_ROLES = ("study", "series", "time", "value", "prediction", "sd", "n", "observable", "kind")
#: size of a unit in a common base unit (mass in kg, length in m, time in s)
UNIT_SIZES = {
    "kilogram": 1.0,
    "gram": 1e-3,
    "milligram": 1e-6,
    "meter": 1.0,
    "centimeter": 1e-2,
    "millimeter": 1e-3,
    "second": 1.0,
    "minute": 60.0,
    "hour": 3600.0,
    "dimensionless": 1.0,
}
#: factor from the time unit of the simulation files to minutes, the unit of the data
TIME_TO_MINUTES = {"min": 1.0, "hr": 60.0}
_ADDED = re.compile(r"^(?P<target>\w+)\s*\+\s*(?P<amount>[-+0-9.eE]+)$")


@dataclass(frozen=True)
class StudiesConfig:
    """Where the data are and how their columns are named.

    Attributes:
        name: Name of the case.
        root: Directory of the local copy of the model repository.
        experiments: Directory below `root` with `<study>/<study>.json`.
        measurements: Table of measurements by the name of the fit it belongs to.
        columns: Name of the column of each role in `COLUMN_ROLES`.
        metadata: Further columns which are kept as they are.
        units: Unit of the model for the ids whose unit in the simulation files differs.
        groups: Group of a series where its name does not tell: study, then series.
        stratify_by: Columns whose values are the conditions of a study, by which the split of the studies
            into three parts is stratified (`data.study_split`); none is a random split by study.
    """

    name: str
    root: Path
    experiments: str
    measurements: dict[str, str]
    columns: dict[str, str]
    metadata: tuple[str, ...]
    units: dict[str, str]
    groups: dict[str, dict[str, str]]
    stratify_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class Dose:
    """A change of a model value during the simulation.

    Attributes:
        time: Model time of the change [min].
        target: Id of the changed state or constant.
        amount: The value to set, or to add to the current value if `add`.
        add: Whether `amount` is added to the current value; the rest of an
            earlier dose which is not dissolved yet stays.
    """

    time: float
    target: str
    amount: float
    add: bool


@dataclass(frozen=True)
class Group:
    """The conditions of one group of a study.

    Attributes:
        study: Name of the study.
        group: Name of the group in the study.
        start: Start of the simulation [min].
        end: End of the simulation [min].
        initial: Values set in the model before the simulation, in model units.
        doses: Further changes during the simulation, by time.
        time_shift: The time of the data is the time of the model plus this [min].
    """

    study: str
    group: str
    start: float
    end: float
    initial: dict[str, float]
    doses: tuple[Dose, ...]
    time_shift: float

    @property
    def repeated(self) -> bool:
        """Whether the group gets doses after the start."""
        return bool(self.doses)


@dataclass(frozen=True)
class StudyData:
    """The measurements of studies with the conditions of their groups.

    Attributes:
        columns: One array per column, all of the same length: `study`, `series`,
            `group`, `fit`, `observable`, `time` [min], `value`, `prediction`, `sd`
            (`nan` if the study gives none), `n` (`nan` if not given), `kind`
            (`training`, `validation` or `outlier`) and the metadata columns.
        groups: The groups by study and name.
    """

    columns: dict[str, np.ndarray]
    groups: dict[tuple[str, str], Group]

    def __len__(self) -> int:
        return len(self.columns["value"])

    def select(self, **criteria: str | Collection[str]) -> "StudyData":
        """The measurements whose columns equal a value, or one of several values.

        Example: `data.select(dosing="SINGLE", kind=("training", "validation"))`.

        Raises:
            KeyError: A criterion names a column which does not exist.
        """
        keep = np.ones(len(self), dtype=bool)
        for name, wanted in criteria.items():
            if name not in self.columns:
                raise KeyError(f"no column {name!r}; the columns are {sorted(self.columns)}")
            values = [wanted] if isinstance(wanted, str) else list(wanted)
            keep &= np.isin(self.columns[name], values)
        return StudyData({name: column[keep] for name, column in self.columns.items()}, self.groups)

    def group_of(self, row: int) -> Group:
        """The group of a measurement."""
        return self.groups[(str(self.columns["study"][row]), str(self.columns["group"][row]))]

    def series(self) -> list[tuple[str, str]]:
        """The series of the measurements as `(study, series)`, in order of appearance."""
        return list(dict.fromkeys(zip(self.columns["study"], self.columns["series"], strict=True)))


def read_studies_config(path: Path) -> StudiesConfig:
    """Reads the table `[studies]` of a data file of `configs/`.

    A relative `root` is relative to the data file; the environment variable `HYBRIDODE_STUDIES` replaces
    it. Nothing is read from `root` here: the directory is checked when the studies are loaded.

    Raises:
        ConfigError: The file has no table `[studies]`, a key is missing or a column role is unknown.
    """
    path = Path(path)
    with path.open("rb") as file:
        data = tomllib.load(file)
    if "studies" not in data:
        raise ConfigError(f"{path}: the data file has no [studies] table")
    raw = data["studies"]
    try:
        source, columns = raw["source"], dict(raw["columns"])
        roles = {role: columns.pop(role) for role in COLUMN_ROLES}
        metadata = tuple(columns.pop("metadata", ()))
        measurements = dict(source["measurements"])
        experiments = source["experiments"]
        root = source["root"]
    except KeyError as error:
        raise ConfigError(f"{path}: missing key {error}") from error
    if columns:
        raise ConfigError(f"{path}: unknown keys in [columns]: {sorted(columns)}")
    root = Path(os.environ.get(STUDIES_ENV, root))
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    return StudiesConfig(
        name=str(data.get("name", path.stem)),
        root=root,
        experiments=experiments,
        measurements=measurements,
        columns=roles,
        metadata=metadata,
        units=dict(raw.get("units", {})),
        groups={study: dict(series) for study, series in raw.get("groups", {}).items()},
        stratify_by=tuple(raw.get("split", {}).get("stratify_by", ())),
    )


def _convert(value: float, unit: str, target: str, name: str) -> float:
    """A value in another unit; units which are not known are an error."""
    for each in (unit, target):
        if each not in UNIT_SIZES:
            raise ConfigError(f"{name}: unit {each!r} is not known, add it to UNIT_SIZES")
    return value * UNIT_SIZES[unit] / UNIT_SIZES[target]


def _dose_list(change: Mapping, to_minutes: float, where: str) -> list[Dose]:
    """The doses of one entry of `changes`: the same values at several times."""
    doses = []
    for target, expression in change["values"].items():
        if isinstance(expression, int | float):
            amount, add = float(expression), False
        elif match := _ADDED.match(str(expression).strip()):
            if match["target"] != target:
                raise ConfigError(f"{where}: {target} is set to an expression of {match['target']}")
            amount, add = float(match["amount"]), True
        else:
            raise ConfigError(f"{where}: the expression {expression!r} of {target} is not supported")
        doses += [Dose(float(time) * to_minutes, target, amount, add) for time in change["times"]]
    return doses


def read_groups(path: Path, config: StudiesConfig) -> dict[str, Group]:
    """The groups of a study file, by name; scans and other kinds of simulations are left out.

    Raises:
        ConfigError: A unit or time unit is not known, or a change is not supported.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    study = document["experiment_id"]
    groups = {}
    for name, simulation in document["simulations"].items():
        if simulation["type"] != "Simulation":
            continue
        where = f"{study}/{name}"
        unit = simulation["time_unit"]
        if unit not in TIME_TO_MINUTES:
            raise ConfigError(f"{where}: time unit {unit!r} is not known")
        to_minutes = TIME_TO_MINUTES[unit]
        initial = {}
        for target, quantity in simulation["preinit_changes"].items():
            model_unit = config.units.get(target, quantity["unit"])
            initial[target] = _convert(
                float(quantity["value"]), quantity["unit"], model_unit, f"{where}/{target}"
            )
        doses = [d for change in simulation["changes"] for d in _dose_list(change, to_minutes, where)]
        groups[name] = Group(
            study=study,
            group=name,
            start=float(simulation["start"]) * to_minutes,
            end=float(simulation["end"]) * to_minutes,
            initial=initial,
            doses=tuple(sorted(doses, key=lambda dose: dose.time)),
            time_shift=float(simulation["time_shift"]) * to_minutes,
        )
    return groups


def _tokens(name: str) -> str:
    """A name with repeated underscores joined, so `API10__CYC100` is `API10_CYC100`."""
    return re.sub(r"_+", "_", name)


def resolve_group(
    study: str, series: str, groups: Collection[str], table: Mapping[str, Mapping[str, str]]
) -> str:
    """The group of a series.

    The table of the configuration decides first, then a study with one group. Otherwise the group is the one
    whose name stands in the name of the series between characters which are no
    letters or digits (`D1` is in `fm_apixaban_D1`, not in `fm_apixaban_D10`); of
    several the longest name, so `API10_CYC100` wins over `API10`. A suffix `_sim` of a group is ignored.

    Raises:
        ConfigError: No group or no single group fits, or the table names a group which does not exist.
    """
    if series in table.get(study, {}):
        group = table[study][series]
        if group not in groups:
            raise ConfigError(
                f"{study}/{series}: the group {group!r} of [groups] does not exist in {sorted(groups)}"
            )
        return group
    if len(groups) == 1:
        return next(iter(groups))
    text = _tokens(series)
    found = {}
    for group in groups:
        key = _tokens(group.removesuffix("_sim"))
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", text):
            found[group] = len(key)
    if not found:
        raise ConfigError(
            f"{study}/{series}: no group fits, add it to [groups.{study}]; the groups are {sorted(groups)}"
        )
    longest = max(found.values())
    best = sorted(group for group, size in found.items() if size == longest)
    if len(best) > 1:
        raise ConfigError(f"{study}/{series}: the groups {best} fit equally well, add it to [groups.{study}]")
    return best[0]


def _read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    """The header and the rows of a tab-separated file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[0].split("\t"), [line.split("\t") for line in lines[1:] if line]


def _number(text: str) -> float:
    """A number, `nan` for an empty field."""
    return float(text) if text.strip() else float("nan")


def load_studies(config: StudiesConfig) -> StudyData:
    """Reads the measurements and the groups and joins them.

    The names of the observables lose their brackets (`[Cve_api]` is `Cve_api`).

    Raises:
        ConfigError: A file or column is missing, or a series has no single group.
    """
    roles = config.columns
    parts: dict[str, list] = {}
    for fit, relative in config.measurements.items():
        path = config.root / relative
        if not path.is_file():
            raise ConfigError(f"{path} does not exist; the data are read from {config.root}")
        header, rows = _read_table(path)
        missing = [name for name in (*roles.values(), *config.metadata) if name not in header]
        if missing:
            raise ConfigError(f"{path}: missing columns {missing}")
        index = {name: header.index(name) for name in header}
        for row in rows:
            record = {
                "study": row[index[roles["study"]]],
                "series": row[index[roles["series"]]],
                "fit": fit,
                "observable": row[index[roles["observable"]]].strip("[]"),
                "time": _number(row[index[roles["time"]]]),
                "value": _number(row[index[roles["value"]]]),
                "prediction": _number(row[index[roles["prediction"]]]),
                "sd": _number(row[index[roles["sd"]]]),
                "n": _number(row[index[roles["n"]]]),
                "kind": row[index[roles["kind"]]],
                **{name: row[index[name]] for name in config.metadata},
            }
            for name, value in record.items():
                parts.setdefault(name, []).append(value)
    studies = sorted(set(parts["study"]))
    groups: dict[tuple[str, str], Group] = {}
    for study in studies:
        path = config.root / config.experiments / study / f"{study}.json"
        if not path.is_file():
            raise ConfigError(f"{path} does not exist")
        groups.update({(study, name): group for name, group in read_groups(path, config).items()})
    cache: dict[tuple[str, str], str] = {}
    group_names = []
    for study, series in zip(parts["study"], parts["series"], strict=True):
        if (study, series) not in cache:
            names = [name for (s, name) in groups if s == study]
            cache[(study, series)] = resolve_group(study, series, names, config.groups)
        group_names.append(cache[(study, series)])
    parts["group"] = group_names
    return StudyData({name: np.asarray(values) for name, values in parts.items()}, groups)
