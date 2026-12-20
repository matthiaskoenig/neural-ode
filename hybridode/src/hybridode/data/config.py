"""The configuration of the data: the model, the patients, the measurements and the noise.

The code contains no model ids, doses, units or covariates. A TOML file of
`configs/data/` (`DataConfig`, `read_data_config`) describes: the SBML model, how
the patients differ (dose and covariates), what is measured (observables with their
noise), the population, the split into train, valid and test, the numerics of the solver and the
seed. The dataset of a run depends on it only.
"""

import hashlib
import itertools
import json
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from sbml2jax.pinned import PinnedModel, fetch

DISTRIBUTIONS = ("uniform", "loguniform", "choice")
#: the strategies of the fit of the mechanistic model: the stages one after the other, or all at once
FIT_STRATEGIES = ("sequential", "global")


class ConfigError(ValueError):
    """A configuration file which cannot be used, with the reason."""


@dataclass(frozen=True)
class ModelConfig:
    """The SBML model: a local file or a pinned download.

    Attributes:
        name: Name of the model (`name` of the table, else the name of the case), the
            directory of a pinned model in the cache.
        path: Local SBML file, or `None` for a pinned model.
        url: URL of a pinned model with the placeholder `{ref}`.
        ref: Commit of a pinned model.
        sha256: Checksum of a pinned model.
    """

    name: str
    path: Path | None = None
    url: str | None = None
    ref: str | None = None
    sha256: str | None = None

    def sbml_path(self) -> Path:
        """The SBML file; a pinned model is downloaded into the cache and verified.

        Raises:
            ConfigError: The local file does not exist.
        """
        if self.path is not None:
            if not self.path.is_file():
                raise ConfigError(f"[model] path {self.path} does not exist")
            return self.path
        assert self.url is not None and self.ref is not None
        return fetch(PinnedModel(name=self.name, url=self.url, ref=self.ref, sha256=self.sha256))


@dataclass(frozen=True)
class Numerics:
    """The numerics of every model which solves the ODE: the mechanistic model and the networks alike.

    Attributes:
        rtol: Relative tolerance of the solver.
        atol: Absolute tolerance of the solver.
        max_steps: Largest number of solver steps of a curve.
    """

    rtol: float = 1e-4
    atol: float = 1e-6
    max_steps: int = 4096

    @property
    def solver(self) -> tuple[float, float, int]:
        """`(rtol, atol, max_steps)`, as a network keeps them."""
        return (self.rtol, self.atol, self.max_steps)


@dataclass(frozen=True)
class Distribution:
    """How a quantity varies between the patients.

    Attributes:
        kind: `uniform` and `loguniform` between `low` and `high`, or `choice` of `values`.
        low: Lower bound.
        high: Upper bound.
        values: The values of a `choice`.
    """

    kind: str
    low: float = 0.0
    high: float = 0.0
    values: tuple[float, ...] = ()

    @property
    def log(self) -> bool:
        """Whether the network sees the logarithm of the quantity (positive, over a ratio scale)."""
        if self.kind == "loguniform":
            return True
        return self.kind == "choice" and min(self.values) > 0


@dataclass(frozen=True)
class Observable:
    """A measured output of the model with the noise `sigma = additive + proportional * value`.

    `cumulative` says that the observable is an amount which only accumulates, such as an excreted
    amount, so it never decreases over time. Only the check of the structure of a prediction reads it,
    which is why it is not part of the hash of the dataset.

    `fit` names the stage of a sequential fit of the mechanistic model whose data hold this observable
    (`PK` or `PD`, the name of a stage in `[fit.parameters]`); the data do not depend on it either.
    """

    proportional: float
    additive: float
    cumulative: bool = False
    fit: str = ""


@dataclass(frozen=True)
class FitParameter:
    """An input of the model which is fitted, with its bounds.

    Attributes:
        lower: Lower bound.
        upper: Upper bound.
        start: Value of the first start of the fit; the other starts are drawn between the bounds.
        log: Whether the fit works on the logarithm of the value, as a parameter which is positive and
            spans orders of magnitude does (the fit of the published model works on log10).
        stage: The fit of the published model this parameter belongs to (`PK` or `PD`), which is the name of
            its measurements in the studies; empty if all parameters are fitted at once.
    """

    lower: float
    upper: float
    start: float | None = None
    log: bool = True
    stage: str = ""


def initial_columns(input_names: tuple[str, ...], observable_names: tuple[str, ...]) -> tuple[int, ...]:
    """The column of the input vector which is the initial value of each observable, `-1` where there is none.

    The inputs and the observables are ids of the same model, so an observable is part of the input vector
    where the id of the dose target or of a covariate is its id: the case sets the initial value of that
    quantity itself (the two populations of the Lotka-Volterra model). Nothing else is read from the name.
    """
    return tuple(input_names.index(name) if name in input_names else -1 for name in observable_names)


@dataclass(frozen=True)
class DataConfig:
    """The data of a run, read from a file of `configs/data/` with `read_data_config`.

    Attributes:
        name: Name of the data, the directory of its runs.
        seed: Seed of the population and the noise, and of the training unless the network
            file sets its own.
        model: The SBML model.
        times: Sampling times of every patient, in the time unit of the model; in the
            file a list, or `{ start, stop, step }`.
        simulation_batch_size: Number of patients simulated at once.
        rtol: Relative tolerance of the simulation which generates the data.
        atol: Absolute tolerance of the simulation which generates the data.
        numerics: The numerics of the models which solve the ODE, `[numerics]`.
        dose_target: State or constant which is set to the dose at the first time.
        dose: Distribution of the dose.
        covariates: Inputs of the model which differ between the patients.
        observables: Measured outputs of the model with their noise.
        n_subjects: Number of patients.
        validation_fraction: `[split]`, fraction of the patients held out of the training, to choose
            the model: its setting and its checkpoint.
        test_fraction: `[split]`, fraction of the patients held out for the final evaluation; no
            decision uses them.
        split_seed: `[split]`, seed of the random split by patient; the same for every model of a case.
        missing_fraction: Fraction of the measurements dropped at random.
        text: The text of the file, copied into every run.
        fit_parameters: The inputs of the model which a fit of the model to these data adjusts, by id.
        fit_strategy: `[fit] strategy`: `sequential` (default) fits the stages of the published fit one after
            the other, `global` fits all parameters to all curves at once and ignores `stage`.
    """

    name: str
    seed: int
    model: ModelConfig
    times: tuple[float, ...]
    simulation_batch_size: int
    rtol: float
    atol: float
    dose_target: str
    dose: Distribution
    covariates: dict[str, Distribution]
    observables: dict[str, Observable]
    n_subjects: int
    validation_fraction: float
    test_fraction: float
    split_seed: int
    missing_fraction: float
    text: str
    numerics: Numerics = field(default_factory=Numerics)
    fit_parameters: dict[str, FitParameter] = field(default_factory=dict)
    fit_strategy: str = "sequential"

    @property
    def subject_inputs(self) -> tuple[str, ...]:
        """Names of the quantities which differ between the patients: the dose target, then the covariates."""
        return (self.dose_target, *self.covariates)

    @property
    def initial_columns(self) -> tuple[int, ...]:
        """For each observable the column of `subject_inputs` which is its initial value, `-1` where none."""
        return initial_columns(self.subject_inputs, tuple(self.observables))

    @property
    def subject_distributions(self) -> tuple[Distribution, ...]:
        """Distributions of `subject_inputs`."""
        return (self.dose, *self.covariates.values())

    def data_hash(self) -> str:
        """Identifies the dataset: a hash of everything the generated data depends on."""
        raw = tomllib.loads(self.text)
        keys = ("seed", "model", "simulation", "dose", "covariates", "observables", "population", "split")
        content = {key: raw.get(key) for key in keys}
        # the check of the structure of a prediction reads `cumulative` and the fit of the mechanistic model
        # reads `fit`; the data do not depend on either
        content["observables"] = {
            name: {key: value for key, value in table.items() if key not in ("cumulative", "fit")}
            for name, table in (raw.get("observables") or {}).items()
        }
        content = json.dumps(content, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:10]


def _distribution(table: dict[str, Any], where: str) -> Distribution:
    kind = table.get("distribution")
    if kind not in DISTRIBUTIONS:
        raise ConfigError(f"[{where}] distribution must be one of {DISTRIBUTIONS}, not {kind!r}")
    if kind == "choice":
        values = tuple(float(value) for value in table.get("values", ()))
        if not values:
            raise ConfigError(f"[{where}] a choice needs `values`")
        return Distribution(kind=kind, values=values)
    try:
        low, high = float(table["low"]), float(table["high"])
    except KeyError as error:
        raise ConfigError(f"[{where}] {kind} needs `low` and `high`") from error
    if not low < high:
        raise ConfigError(f"[{where}] low must be below high")
    if kind == "loguniform" and low <= 0:
        raise ConfigError(f"[{where}] loguniform needs a positive `low`")
    return Distribution(kind=kind, low=low, high=high)


def _fit_parameters(tables: dict[str, Any]) -> dict[str, FitParameter]:
    """The `[fit.parameters.<id>]` tables: bounds, the first start and the scale of each fitted input."""
    parameters = {}
    for name, table in tables.items():
        where = f"fit.parameters.{name}"
        try:
            lower, upper = float(table["lower"]), float(table["upper"])
        except KeyError as error:
            raise ConfigError(f"[{where}] needs `lower` and `upper`") from error
        log = bool(table.get("log", True))
        start = float(table["start"]) if "start" in table else None
        if not lower < upper:
            raise ConfigError(f"[{where}] lower must be below upper")
        if log and lower <= 0:
            raise ConfigError(f"[{where}] a logarithmic parameter needs a positive `lower`")
        if start is not None and not lower <= start <= upper:
            raise ConfigError(f"[{where}] start must be between lower and upper")
        parameters[name] = FitParameter(
            lower=lower, upper=upper, start=start, log=log, stage=str(table.get("stage", ""))
        )
    return parameters


def _model(table: dict[str, Any], name: str, directory: Path) -> ModelConfig:
    name = str(table.get("name", name))
    if "path" in table:
        return ModelConfig(name=name, path=(directory / table["path"]).resolve())
    missing = [key for key in ("url", "ref", "sha256") if key not in table]
    if missing:
        raise ConfigError(
            f"[model] needs `path`, or `url`, `ref` and `sha256` (missing: {', '.join(missing)})"
        )
    return ModelConfig(name=name, url=table["url"], ref=table["ref"], sha256=table["sha256"])


def _times(value: list[float] | dict[str, float]) -> tuple[float, ...]:
    """The sampling times: a list, or `{ start, stop, step }` with both ends included."""
    if not isinstance(value, dict):
        return tuple(float(time) for time in value)
    start, stop, step = (float(value[key]) for key in ("start", "stop", "step"))
    n_steps = (stop - start) / step if step > 0 else 0.0
    if n_steps < 1 or abs(n_steps - round(n_steps)) > 1e-9:
        raise ConfigError("[simulation] times needs a positive `step` which divides `stop - start`")
    return tuple(start + k * step for k in range(round(n_steps) + 1))


def _numerics(table: dict[str, Any]) -> Numerics:
    """The `[numerics]` table; a key which is missing keeps the default of `Numerics`."""
    default = Numerics()
    numerics = Numerics(
        rtol=float(table.get("rtol", default.rtol)),
        atol=float(table.get("atol", default.atol)),
        max_steps=int(table.get("max_steps", default.max_steps)),
    )
    if numerics.rtol <= 0 or numerics.atol <= 0:
        raise ConfigError("[numerics] rtol and atol must be positive")
    if numerics.max_steps < 1:
        raise ConfigError("[numerics] max_steps must be at least 1")
    return numerics


def _fraction(value: float, where: str) -> float:
    if not 0.0 <= value < 1.0:
        raise ConfigError(f"{where} must be in [0, 1), not {value}")
    return float(value)


def read_data_config(path: Path) -> DataConfig:
    """Reads and checks a data file of `configs/data/`.

    Ids of the model (dose target, covariates, observables) are checked against
    the model when the data is generated, see `hybridode.data.simulate.panel_model`.

    Raises:
        ConfigError: A table or key is missing or has a value which cannot be used.
    """
    path = Path(path)
    return parse_data_config(path.read_text(), path.parent, path.name)


def parse_data_config(text: str, directory: Path, source: str = "data.toml") -> DataConfig:
    """The data configuration from the text of a data file, checked.

    A model `path` is relative to `directory`.

    Raises:
        ConfigError: A table or key is missing or has a value which cannot be used.
    """
    raw = tomllib.loads(text)
    try:
        simulation, population = raw["simulation"], raw["population"]
        times = _times(simulation["times"])
        if len(times) < 2 or any(b <= a for a, b in itertools.pairwise(times)):
            raise ConfigError("[simulation] times must be at least two increasing values")
        observables = {
            name: Observable(
                proportional=float(table["proportional"]),
                additive=float(table["additive"]),
                cumulative=bool(table.get("cumulative", False)),
                fit=str(table.get("fit", "")),
            )
            for name, table in raw["observables"].items()
        }
        if not observables:
            raise ConfigError("[observables] needs at least one observable")
        if any(
            o.proportional < 0 or o.additive < 0 or o.proportional + o.additive == 0
            for o in observables.values()
        ):
            raise ConfigError("[observables] noise must be non-negative and not zero")
        numerics = _numerics(raw.get("numerics", {}))
        split = raw["split"]
        config = DataConfig(
            name=str(raw["name"]),
            seed=int(raw["seed"]),
            model=_model(raw["model"], str(raw["name"]), directory),
            times=times,
            simulation_batch_size=int(simulation.get("batch_size", 64)),
            rtol=float(simulation.get("rtol", 1e-8)),
            atol=float(simulation.get("atol", 1e-10)),
            dose_target=str(raw["dose"]["target"]),
            dose=_distribution(raw["dose"], "dose"),
            covariates={
                name: _distribution(table, f"covariates.{name}")
                for name, table in raw.get("covariates", {}).items()
            },
            observables=observables,
            n_subjects=int(population["n_subjects"]),
            validation_fraction=_fraction(split["validation_fraction"], "[split] validation_fraction"),
            test_fraction=_fraction(split["test_fraction"], "[split] test_fraction"),
            split_seed=int(split.get("seed", raw["seed"])),
            missing_fraction=_fraction(
                population.get("missing_fraction", 0.0), "[population] missing_fraction"
            ),
            text=text,
            numerics=numerics,
            fit_parameters=_fit_parameters(raw.get("fit", {}).get("parameters", {})),
            fit_strategy=str(raw.get("fit", {}).get("strategy", "sequential")),
        )
    except KeyError as error:
        raise ConfigError(f"{source}: missing {error}") from error
    if config.fit_strategy not in FIT_STRATEGIES:
        raise ConfigError(f"[fit] strategy must be one of {FIT_STRATEGIES}, not {config.fit_strategy!r}")
    if config.n_subjects < 3 or config.simulation_batch_size < 1:
        raise ConfigError("[population] n_subjects must be at least 3 and [simulation] batch_size at least 1")
    if config.validation_fraction + config.test_fraction >= 1:
        raise ConfigError("[split] validation_fraction and test_fraction must leave patients for training")
    if config.dose_target in config.covariates:
        raise ConfigError(f"{config.dose_target!r} is the dose target and cannot be a covariate")
    return config


def _toml_value(value: object) -> str:
    """One value of a TOML file: numbers, strings, booleans and lists of them."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise ConfigError(f"a value of type {type(value).__name__} cannot be written to a configuration file")


def toml_text(raw: dict, prefix: str = "") -> str:
    """The text of a parsed configuration file: its plain keys first, then its tables."""
    lines = [f"{key} = {_toml_value(value)}" for key, value in raw.items() if not isinstance(value, dict)]
    for key, value in raw.items():
        if isinstance(value, dict):
            lines += ["", f"[{prefix}{key}]", toml_text(value, f"{prefix}{key}.").rstrip("\n")]
    return "\n".join(lines).strip("\n") + "\n"


def override_data_config(base: DataConfig, values: dict[str, object]) -> DataConfig:
    """The configuration with other `[numerics]`, as the trials of a study of the numerics have them.

    The data do not depend on the numerics of the models, so the dataset stays the same. The `text` of the
    result is the configuration which was run (without the comments of the file it comes from).

    Args:
        base: The configuration to change.
        values: New values by the key with its table, `"numerics.rtol"`, `"numerics.atol"` or
            `"numerics.max_steps"`.

    Raises:
        ConfigError: A key of another table, or a value which cannot be used.
    """
    raw = tomllib.loads(base.text)
    table = dict(raw.get("numerics", {}))
    for key, value in values.items():
        if not key.startswith("numerics."):
            raise ConfigError(
                f"{key!r} is no quantity of [numerics]: only the numerics of a case are overridden"
            )
        table[key.removeprefix("numerics.")] = value
    raw["numerics"] = table
    return replace(base, numerics=_numerics(table), text=toml_text(raw))
