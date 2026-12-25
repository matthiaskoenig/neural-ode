"""The configuration of the data: the model, the patients, the measurements and the noise.

The code contains no model ids, doses, units or covariates. A TOML file of
`configs/` (`DataConfig`, `read_data_config`) describes: the SBML model, how the patients differ (the
initial values `u0` in `[initial]`, the known properties of the patients `p_cov` in `[covariates]`, the
global parameters `p_model` in `[parameters]`), what is measured (observables with their noise), the data
regime (`noise_free`, `noisy` or `studies`) and whether the full vector or its projection is observed, the
population, the split into train, valid and test, the numerics of the solver and the seed. The dataset of
a run depends on it only.
"""

import hashlib
import itertools
import json
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from sbml2jax.pinned import PinnedModel, fetch

DISTRIBUTIONS = ("uniform", "loguniform", "choice")
#: the strategies of the fit of the mechanistic model: the stages one after the other, or all at once
FIT_STRATEGIES = ("sequential", "global")
#: the data regimes: the full vector without noise and without missing values, or with both, or the
#: measurements of clinical studies (the table `[studies]`)
REGIMES = ("noise_free", "noisy", "studies")
#: the keys of a table of `[initial]`, `[covariates]` or `[parameters]` which describe a distribution
DISTRIBUTION_KEYS = ("distribution", "low", "high", "values")
#: which vector is observed: the full vector, or the projection `y` (the observables marked `projected`)
OBSERVED = ("full", "projected")
#: the role of an observable: a dynamic state `u`, or a derived algebraic state `w = h(u, p)`
ROLES = ("state", "derived")
#: the measures of the shape of a curve: the PK endpoints, or the cycles of a periodic system
CURVE_METRICS = ("pk", "oscillation")
#: how a term of an invariant reads its observable: the value itself, or its natural logarithm
INVARIANT_TRANSFORMS = ("linear", "log")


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
    mechanistic_solver: str = "Kvaerno5"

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
    """A quantity of the model which is observed, with the noise `sigma = additive + proportional * value`.

    `role` is `state` for a dynamic state `u(t)` (also as concentration) and `derived` for an algebraic
    state `w(t) = h(u(t), p)`. `full` and `projected` say whether the quantity belongs to the full vector
    (`u` and `w`) and to the projected measurement vector `y`, which is what `observed` of the data file
    selects; they do not need to be nested (a concentration is in `y` but not among the states).

    `cumulative` says that the observable is an amount which only accumulates, such as an excreted
    amount, so it never decreases over time. Only the check of the structure of a prediction reads it,
    which is why it is not part of the hash of the dataset.

    `fit` names the stage of a sequential fit of the mechanistic model whose data hold this observable
    (`PK` or `PD`, the name of a stage in `[parameters]`); the data do not depend on it either.
    """

    proportional: float
    additive: float
    role: str = "state"
    full: bool = True
    projected: bool = True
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


@dataclass(frozen=True)
class ModelParameter:
    """A global parameter `p_model` of the model: its bounds in the fit and how it varies, if it does.

    Attributes:
        bounds: The bounds, the first start and the stage of the fit of the mechanistic model.
        distribution: How the parameter varies between the trajectories of simulated data, `None`
            for a parameter which is the same for every trajectory (the constants of a published model).
    """

    bounds: FitParameter
    distribution: Distribution | None = None


@dataclass(frozen=True)
class Balance:
    """A mass balance of the system, which a physical prediction keeps: the amounts add up to the dose.

    Attributes:
        total: The initial value (a name of `[initial]`) which the weighted sum of the observables keeps.
        terms: The observables of the sum with their coefficient: a number, or the name of an input of the
            model (a parameter, such as the volume which turns a concentration into an amount), whose value
            is the patient's where it varies.
    """

    total: str
    terms: dict[str, float | str]


@dataclass(frozen=True)
class InvariantTerm:
    """One summand of a conserved quantity of the system.

    Attributes:
        observable: The observable the term reads.
        coefficient: Its factor: a number, or the name of a parameter or covariate of the system, whose
            value is the trajectory's where it varies.
        transform: `linear` for the value itself, `log` for its natural logarithm (which needs a
            strictly positive prediction).
        weight: A further factor, `-1` for a term which is subtracted.
    """

    observable: str
    coefficient: float | str
    transform: str = "linear"
    weight: float = 1.0


@dataclass(frozen=True)
class Invariant:
    """A quantity which the exact solution of the system keeps along every trajectory.

    The code knows no system: the terms of the sum come from the data file, so the same measures run on
    any system which states one.

    Attributes:
        name: What the quantity is called in the tables and figures, e.g. `V`.
        terms: The summands; their sum is the value of the invariant at a time.
    """

    name: str
    terms: tuple[InvariantTerm, ...]


@dataclass(frozen=True)
class DataConfig:
    """The data of a run, read from a file of `configs/` with `read_data_config`.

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
        regime: `noise_free` (full vector without noise and without missing values), `noisy`, or `studies`
            (the measurements of the table `[studies]`).
        observed: `full` (every observable marked `full`) or `projected` (the measurement vector `y`: every
            observable marked `projected`).
        initial: `[initial]`, the initial values `u0` (states or constants of the model) which differ between
            the patients, with their distribution; the other initial values keep their value in the model.
        covariates: `[covariates]`, the known properties `p_cov` of the patients (inputs of the model,
            constant in time) which always differ between them and are a known input of every variant.
        parameters: `[parameters]`, the global parameters `p_model` (inputs of the model) with the bounds of
            their fit and, for simulated data, a distribution.
        vary_parameters: Whether the parameters with a distribution differ between the trajectories, as a
            known input beside the covariates (`true`), or are the same for every trajectory, at their
            value in the model, and are what the mechanistic model fits (`false`). A parameter without a
            distribution is always global.
        observables: The observed quantities of the model with their noise.
        n_subjects: Number of patients.
        validation_fraction: `[split]`, fraction of the patients held out of the training, to choose
            the model: its setting and its checkpoint.
        test_fraction: `[split]`, fraction of the patients held out for the final evaluation; no
            decision uses them.
        split_seed: `[split]`, seed of the random split by patient; the same for every model of a case.
        missing_fraction: `[population]`, fraction of the measurements dropped at random (regime `noisy`).
        text: The text of the file, copied into every run.
        fit_strategy: `[fit] strategy`: `sequential` (default) fits the stages of the published fit one after
            the other, `global` fits all parameters to all curves at once and ignores `stage`.
        extrapolation_stop: `[extrapolation] stop`, the end of the horizon beyond the sampling window on
            which the extrapolation error is measured, in the time unit of the model; `None` leaves it to
            the protocol (the window length times its factor beyond the last sampling time).
        balance: `[balance]`, the mass balance which a prediction of the observables must keep, or `None`.
        curve_metrics: `[evaluation] curve_metrics`: `pk` (the PK endpoints AUC, Cmax and tmax) or
            `oscillation` (the cycle measures of a periodic system).
        cycle_pair: `[evaluation] cycle_pair`, the two observables whose cycles are paired for the phase
            lag (the leading one first), or `None` where the system has no such pair.
        invariant: `[evaluation.invariant]`, the conserved quantity of the system, or `None`.
    """

    name: str
    seed: int
    model: ModelConfig
    times: tuple[float, ...]
    simulation_batch_size: int
    rtol: float
    atol: float
    regime: str
    observed: str
    initial: dict[str, Distribution]
    covariates: dict[str, Distribution]
    parameters: dict[str, ModelParameter]
    vary_parameters: bool
    observables: dict[str, Observable]
    n_subjects: int
    validation_fraction: float
    test_fraction: float
    split_seed: int
    missing_fraction: float
    text: str
    numerics: Numerics = field(default_factory=Numerics)
    generator_solver: str = "Kvaerno5"
    curve_metrics: str = "pk"
    cycle_pair: tuple[str, str] | None = None
    invariant: Invariant | None = None
    fit_strategy: str = "sequential"
    extrapolation_stop: float | None = None
    balance: Balance | None = None

    @property
    def varying_parameters(self) -> dict[str, Distribution]:
        """The parameters which differ between the trajectories: those with a distribution, if they vary."""
        if not self.vary_parameters:
            return {}
        return {name: p.distribution for name, p in self.parameters.items() if p.distribution is not None}

    @property
    def fit_parameters(self) -> dict[str, FitParameter]:
        """The global parameters `p_fit` which the fit of the mechanistic model adjusts, by id.

        Every parameter which is the same for every trajectory: all of them if the parameters do not vary,
        else those without a distribution. A quantity is never a known input and a fitted parameter at once.
        """
        varying = self.varying_parameters
        return {name: p.bounds for name, p in self.parameters.items() if name not in varying}

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Names of the inputs which differ between the trajectories: covariates, then parameters."""
        return (*self.covariates, *self.varying_parameters)

    @property
    def input_names(self) -> tuple[str, ...]:
        """Names of the quantities which differ between the trajectories: initial values, then parameters."""
        return (*self.initial, *self.parameter_names)

    @property
    def input_distributions(self) -> tuple[Distribution, ...]:
        """Distributions of `input_names`."""
        return (*self.initial.values(), *self.covariates.values(), *self.varying_parameters.values())

    @property
    def observable_names(self) -> tuple[str, ...]:
        """Every observable of the file, the order of the columns of a simulation."""
        return tuple(self.observables)

    @property
    def full_names(self) -> tuple[str, ...]:
        """The observables of the full vector `(u, w)`."""
        return tuple(name for name, o in self.observables.items() if o.full)

    @property
    def measured_names(self) -> tuple[str, ...]:
        """The observables which are measured: the full vector, or the projection `y`."""
        key = "full" if self.observed == "full" else "projected"
        return tuple(name for name, o in self.observables.items() if getattr(o, key))

    @property
    def missing(self) -> float:
        """The fraction of the measurements which is dropped: only in the regime `noisy`."""
        return self.missing_fraction if self.regime == "noisy" else 0.0

    def noise(self, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """The `(additive, proportional)` noise of observables: zero except in the regime `noisy`."""
        if self.regime != "noisy":
            return np.zeros(len(names)), np.zeros(len(names))
        return (
            np.asarray([self.observables[name].additive for name in names]),
            np.asarray([self.observables[name].proportional for name in names]),
        )

    def data_hash(self) -> str:
        """Identifies the dataset: a hash of everything the generated data depends on."""
        raw = tomllib.loads(self.text)
        keys = (
            "seed",
            "regime",
            "observed",
            "model",
            "simulation",
            "initial",
            "covariates",
            "observables",
            "population",
            "split",
        )
        content = {key: raw.get(key) for key in keys}
        # regime, observed and vary_parameters as the configuration has them (not as the text has them)
        content["regime"], content["observed"] = self.regime, self.observed
        content["generator_solver"] = self.generator_solver
        content["vary_parameters"] = self.vary_parameters
        # only the distribution of a parameter which varies is data: its bounds in the fit are not
        content["parameters"] = {
            name: {key: value for key, value in table.items() if key in DISTRIBUTION_KEYS}
            for name, table in (raw.get("parameters") or {}).items()
            if name in self.varying_parameters
        }
        content["studies"] = raw.get("studies") if self.regime == "studies" else None
        # the check of the structure of a prediction reads `cumulative`, the fit of the mechanistic model
        # reads `fit` and `role` only names the kind of an observable; the data do not depend on any of them
        content["observables"] = {
            name: {key: value for key, value in table.items() if key not in ("cumulative", "fit", "role")}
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


def _model_parameters(tables: dict[str, Any]) -> dict[str, ModelParameter]:
    """The `[parameters.<id>]` tables of the bounds of the fit and, where there is one, the distribution.

    A table has the bounds, the first start, the scale and the stage of the fit of the mechanistic model, and
    the distribution of a parameter which varies between the trajectories of simulated data.
    """
    parameters = {}
    for name, table in tables.items():
        where = f"parameters.{name}"
        try:
            lower, upper = float(table["lower"]), float(table["upper"])
        except KeyError as error:
            raise ConfigError(f"[{where}] needs `lower` and `upper`, the bounds of the fit") from error
        log = bool(table.get("log", True))
        start = float(table["start"]) if "start" in table else None
        if not lower < upper:
            raise ConfigError(f"[{where}] lower must be below upper")
        if log and lower <= 0:
            raise ConfigError(f"[{where}] a logarithmic parameter needs a positive `lower`")
        if start is not None and not lower <= start <= upper:
            raise ConfigError(f"[{where}] start must be between lower and upper")
        bounds = FitParameter(
            lower=lower, upper=upper, start=start, log=log, stage=str(table.get("stage", ""))
        )
        distribution = _distribution(table, where) if "distribution" in table else None
        parameters[name] = ModelParameter(bounds, distribution)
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


def _balance(table: dict[str, Any]) -> Balance:
    """The `[balance]` table: `total` and the `[balance.terms]` of observable and coefficient."""
    terms = {
        str(name): value if isinstance(value, str) else float(value)
        for name, value in table.get("terms", {}).items()
    }
    if "total" not in table or not terms:
        raise ConfigError("[balance] needs `total` and a table `[balance.terms]` of at least one observable")
    return Balance(total=str(table["total"]), terms=terms)


def _invariant(table: dict[str, Any]) -> Invariant:
    """The `[evaluation.invariant]` table: a `name` and the summands `[[evaluation.invariant.terms]]`."""
    terms = []
    for term in table.get("terms", ()):
        if not isinstance(term, dict) or "observable" not in term or "coefficient" not in term:
            raise ConfigError("a term of [evaluation.invariant] needs `observable` and `coefficient`")
        coefficient = term["coefficient"]
        terms.append(
            InvariantTerm(
                observable=str(term["observable"]),
                coefficient=coefficient if isinstance(coefficient, str) else float(coefficient),
                transform=str(term.get("transform", "linear")),
                weight=float(term.get("weight", 1.0)),
            )
        )
    if "name" not in table or not terms:
        raise ConfigError("[evaluation.invariant] needs `name` and at least one term under `terms`")
    if any(term.transform not in INVARIANT_TRANSFORMS for term in terms):
        raise ConfigError(f"a term of [evaluation.invariant] has a transform outside {INVARIANT_TRANSFORMS}")
    return Invariant(name=str(table["name"]), terms=tuple(terms))


def _cycle_pair(value: object) -> tuple[str, str]:
    """The `[evaluation] cycle_pair`: the leading and the lagging observable of the paired cycles."""
    if not isinstance(value, list | tuple) or len(value) != 2 or value[0] == value[1]:
        raise ConfigError("[evaluation] cycle_pair must name two different observables")
    return (str(value[0]), str(value[1]))


def _solver_name(value: str) -> str:
    """Canonical diffrax class name for a configured integration method."""
    for name in ("Kvaerno5", "Tsit5", "Dopri5"):
        if value.lower() == name.lower():
            return name
    raise ConfigError(f"unknown mechanistic solver {value!r}")


def _numerics(table: dict[str, Any]) -> Numerics:
    """The `[numerics]` table; a key which is missing keeps the default of `Numerics`."""
    default = Numerics()
    numerics = Numerics(
        mechanistic_solver=_solver_name(str(table.get("mechanistic_solver", default.mechanistic_solver))),
        rtol=float(table.get("rtol", default.rtol)),
        atol=float(table.get("atol", default.atol)),
        max_steps=int(table.get("max_steps", default.max_steps)),
    )
    if numerics.rtol <= 0 or numerics.atol <= 0:
        raise ConfigError("[numerics] rtol and atol must be positive")
    if numerics.max_steps < 1:
        raise ConfigError("[numerics] max_steps must be at least 1")
    return numerics


def _flag(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where} must be true or false, not {value!r}")
    return value


def _fraction(value: float, where: str) -> float:
    if not 0.0 <= value < 1.0:
        raise ConfigError(f"{where} must be in [0, 1), not {value}")
    return float(value)


def read_data_config(path: Path) -> DataConfig:
    """Reads and checks a data file of `configs/`.

    Ids of the model (initial values, parameters, observables) are checked against
    the model when the data is generated, see `hybridode.data.simulate.mechanistic_model`.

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
                role=str(table.get("role", "state")),
                full=bool(table.get("full", True)),
                projected=bool(table.get("projected", True)),
                cumulative=bool(table.get("cumulative", False)),
                fit=str(table.get("fit", "")),
            )
            for name, table in raw["observables"].items()
        }
        if not observables:
            raise ConfigError("[observables] needs at least one observable")
        if any(o.proportional < 0 or o.additive < 0 for o in observables.values()):
            raise ConfigError("[observables] noise must be non-negative")
        for name, observable in observables.items():
            if observable.role not in ROLES:
                raise ConfigError(
                    f"[observables.{name}] role must be one of {ROLES}, not {observable.role!r}"
                )
        numerics = _numerics(raw.get("numerics", {}))
        evaluation = raw.get("evaluation", {})
        split = raw["split"]
        config = DataConfig(
            name=str(raw["name"]),
            seed=int(raw["seed"]),
            model=_model(raw["model"], str(raw["name"]), directory),
            times=times,
            generator_solver=_solver_name(str(simulation.get("solver", "Kvaerno5"))),
            invariant=_invariant(evaluation["invariant"]) if "invariant" in evaluation else None,
            cycle_pair=_cycle_pair(evaluation["cycle_pair"]) if "cycle_pair" in evaluation else None,
            curve_metrics=str(evaluation.get("curve_metrics", "pk")),
            simulation_batch_size=int(simulation.get("batch_size", 64)),
            rtol=float(simulation.get("rtol", 1e-8)),
            atol=float(simulation.get("atol", 1e-10)),
            regime=str(raw["regime"]),
            observed=str(raw["observed"]),
            initial={name: _distribution(table, f"initial.{name}") for name, table in raw["initial"].items()},
            covariates={
                name: _distribution(table, f"covariates.{name}")
                for name, table in raw.get("covariates", {}).items()
            },
            parameters=_model_parameters(raw["parameters"]),
            vary_parameters=_flag(raw.get("vary_parameters", False), "vary_parameters"),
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
            fit_strategy=str(raw.get("fit", {}).get("strategy", "sequential")),
            extrapolation_stop=(
                float(raw["extrapolation"]["stop"]) if "stop" in raw.get("extrapolation", {}) else None
            ),
            balance=_balance(raw["balance"]) if "balance" in raw else None,
        )
    except KeyError as error:
        raise ConfigError(f"{source}: missing {error}") from error
    if config.curve_metrics not in CURVE_METRICS:
        raise ConfigError(f"[evaluation] curve_metrics must be one of {CURVE_METRICS}")
    if config.cycle_pair is not None and not set(config.cycle_pair) <= set(config.observables):
        raise ConfigError("[evaluation] cycle_pair must name observables of the file")
    for term in config.invariant.terms if config.invariant is not None else ():
        if term.observable not in config.observables:
            raise ConfigError(f"[evaluation.invariant] {term.observable} is no observable of the file")
        if isinstance(term.coefficient, str) and term.coefficient not in (
            *config.covariates,
            *config.parameters,
        ):
            raise ConfigError(
                f"[evaluation.invariant] {term.coefficient} is no covariate or parameter of the file"
            )
    if config.regime == "noise_free" and config.observed == "projected":
        raise ConfigError("noise_free requires full observations")
    if config.fit_strategy not in FIT_STRATEGIES:
        raise ConfigError(f"[fit] strategy must be one of {FIT_STRATEGIES}, not {config.fit_strategy!r}")
    if config.extrapolation_stop is not None and config.extrapolation_stop <= times[-1]:
        raise ConfigError("[extrapolation] stop must lie after the last sampling time")
    if config.n_subjects < 3 or config.simulation_batch_size < 1:
        raise ConfigError("[population] n_subjects must be at least 3 and [simulation] batch_size at least 1")
    if config.validation_fraction + config.test_fraction >= 1:
        raise ConfigError("[split] validation_fraction and test_fraction must leave patients for training")
    if config.regime not in REGIMES:
        raise ConfigError(f"regime must be one of {REGIMES}, not {config.regime!r}")
    if config.regime == "studies" and "studies" not in raw:
        raise ConfigError(f'regime = "studies" needs a [studies] table, which {source} does not have')
    if config.observed not in OBSERVED:
        raise ConfigError(f"observed must be one of {OBSERVED}, not {config.observed!r}")
    if not config.input_names:
        raise ConfigError(
            "[initial], [covariates] or [parameters] needs a quantity which varies between the patients"
        )
    tables = (config.initial, config.covariates, config.parameters)
    twice = sorted(
        name for k, table in enumerate(tables) for name in table if any(name in o for o in tables[:k])
    )
    if twice:
        raise ConfigError(
            f"{twice} are in more than one of [initial], [covariates] and [parameters], "
            "both an initial value and a parameter"
        )
    if not config.measured_names:
        raise ConfigError(f"observed = {config.observed!r} leaves no observable")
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


def _toml_key(key: str) -> str:
    """A key of a TOML file, quoted where it is not a bare key (e.g. a key with a dot)."""
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key)


def _is_tables(value: object) -> bool:
    """Whether a value is a non-empty list of tables, which a file writes as `[[array of tables]]`."""
    return isinstance(value, list) and bool(value) and all(isinstance(item, dict) for item in value)


def toml_text(raw: dict, prefix: str = "") -> str:
    """The text of a parsed configuration file: its plain keys first, then its tables."""
    lines = [
        f"{_toml_key(key)} = {_toml_value(value)}"
        for key, value in raw.items()
        if not isinstance(value, dict) and not _is_tables(value)
    ]
    for key, value in raw.items():
        path = f"{prefix}{_toml_key(key)}"
        if isinstance(value, dict):
            lines += ["", f"[{path}]", toml_text(value, f"{path}.").rstrip("\n")]
        elif _is_tables(value):
            for item in value:
                lines += ["", f"[[{path}]]", toml_text(item, f"{path}.").rstrip("\n")]
    return "\n".join(lines).strip("\n") + "\n"


def with_regime(base: DataConfig, regime: str) -> DataConfig:
    """The configuration in another data regime, with the regime in its `text` as well.

    A run copies the `text` of its configuration, from which the evaluation reads the data again; a regime
    which is only set on the `DataConfig` would be lost there, and the run would look for another dataset.
    The `text` of the result is the configuration which was run (without the comments of the file).

    Raises:
        ConfigError: The regime is not one of `REGIMES`.
    """
    if regime not in REGIMES:
        raise ConfigError(f"regime must be one of {REGIMES}, not {regime!r}")
    raw = tomllib.loads(base.text)
    if regime == "studies" and "studies" not in raw:
        raise ConfigError(f'regime = "studies" needs a [studies] table, which {base.name} does not have')
    raw["regime"] = regime
    if regime == "noise_free":
        raw["observed"] = "full"
    return replace(base, regime=regime, observed=raw["observed"], text=toml_text(raw))


def with_vary_parameters(base: DataConfig, vary_parameters: bool) -> DataConfig:
    """The configuration with the parameters varying between the trajectories, or not, in its `text` as well.

    See `with_regime` for why the text is changed too. The data are another dataset, so the hash differs.
    """
    raw = tomllib.loads(base.text)
    raw["vary_parameters"] = _flag(vary_parameters, "vary_parameters")
    return replace(base, vary_parameters=vary_parameters, text=toml_text(raw))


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
