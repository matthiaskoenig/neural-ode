"""The configuration of a run: what is learned (data) and how (network and training).

The code contains no model ids, doses, units or covariates. Two TOML files
describe a run:

- the data (`configs/data/`, `DataConfig`): the SBML model, how the patients
  differ (dose and covariates), what is measured (observables with their
  noise), the population and the seed;
- the learning (`configs/networks/`, `LearningConfig`): the network and its
  training.

The same data can be learned by different networks, and the same network can
learn different data; the dataset of a run depends on the data only.
"""

import hashlib
import itertools
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbml2jax.pinned import PinnedModel, fetch

DISTRIBUTIONS = ("uniform", "loguniform", "choice")
ACTIVATIONS = ("tanh", "relu", "gelu", "softplus")
LOSSES = ("nll", "mse")
#: output forms of the SimpleNN-Surrogate: one time point per call, the whole curve on the
#: time grid, or the whole curve as a spline over smooth basis functions
OUTPUT_FORMS = ("pointwise", "grid", "grid_interpol")
#: how a network is used: the SimpleNN-Surrogate (A) predicts the curve, the
#: NeuralODE-Surrogate (B1) is the right-hand side of an ODE on the observables,
#: the LatentODE-Surrogate (B2) one on a latent state with an encoder and a
#: decoder. The variant is not part of a network file, which describes the
#: network and its training only.
VARIANTS = ("simple_nn", "neural_ode", "latent_ode")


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
    """A measured output of the model with the noise `sigma = additive + proportional * value`."""

    proportional: float
    additive: float


@dataclass(frozen=True)
class NetworkConfig:
    """Hidden layers of the network.

    Attributes:
        width: Units of a hidden layer.
        depth: Hidden layers.
        activation: Activation of the hidden layers.
        basis_functions: Cubic B-splines of a curve in the output form
            `grid_interpol`, at least 4; the other forms do not use it.
        time_input: Whether the time is an input of the right-hand side; only
            the variants which solve an ODE use it, as the four keys below.
        rtol: Relative tolerance of the solver.
        atol: Absolute tolerance of the solver.
        max_steps: Largest number of solver steps of a curve.
        latent_size: Components of the latent state of the LatentODE-Surrogate,
            at least 1; the other variants do not use it. It decides what the
            state can carry, not the size of the networks: the three networks
            have the hidden layers of `width` and `depth` like every other
            variant.
    """

    width: int
    depth: int
    activation: str
    basis_functions: int = 12
    time_input: bool = True
    rtol: float = 1e-4
    atol: float = 1e-6
    max_steps: int = 4096
    latent_size: int = 8


@dataclass(frozen=True)
class TrainingConfig:
    """Settings of the training: Adam on batches of patients, then L-BFGS on all.

    Attributes:
        batch_size: Patients per Adam step.
        adam_steps: Number of Adam steps.
        learning_rate: Initial learning rate of Adam.
        lbfgs_steps: Number of L-BFGS steps.
        eval_every: Adam steps between two evaluations.
        loss: `nll`, the negative log-likelihood under a trained error model,
            or `mse`, the mean squared error of the standardized values.
        weight_decay: Decay of the weight matrices in the Adam phase (AdamW);
            0 is plain Adam.
        horizons: The fractions of the sampling times on which the training runs
            one after the other, increasing and ending with 1; the Adam steps are
            divided between them and L-BFGS runs on the last. Only the variants
            which solve an ODE use it, the others train on the whole curve.
        seed: Seed of the initial weights and the batches; `None` takes the
            seed of the data.
    """

    batch_size: int
    adam_steps: int
    learning_rate: float
    lbfgs_steps: int
    eval_every: int
    loss: str = "nll"
    weight_decay: float = 0.0
    horizons: tuple[float, ...] = (1.0,)
    seed: int | None = None


@dataclass(frozen=True)
class DataConfig:
    """The data of a run, read from a file of `configs/data/` with `read_data_config`.

    Attributes:
        name: Name of the data, the directory of its runs.
        seed: Seed of the population, the noise and the split, and of the training
            unless the network file sets its own.
        model: The SBML model.
        times: Sampling times of every patient, in the time unit of the model; in the
            file a list, or `{ start, stop, step }`.
        simulation_batch_size: Number of patients simulated at once.
        rtol: Relative tolerance of the simulation.
        atol: Absolute tolerance of the simulation.
        dose_target: State or constant which is set to the dose at the first time.
        dose: Distribution of the dose.
        covariates: Inputs of the model which differ between the patients.
        observables: Measured outputs of the model with their noise.
        n_subjects: Number of patients.
        validation_fraction: Fraction of the patients held out of the training.
        missing_fraction: Fraction of the measurements dropped at random.
        text: The text of the file, copied into every run.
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
    missing_fraction: float
    text: str

    @property
    def subject_inputs(self) -> tuple[str, ...]:
        """Names of the quantities which differ between the patients: the dose target, then the covariates."""
        return (self.dose_target, *self.covariates)

    @property
    def subject_distributions(self) -> tuple[Distribution, ...]:
        """Distributions of `subject_inputs`."""
        return (self.dose, *self.covariates.values())

    def data_hash(self) -> str:
        """Identifies the dataset: a hash of everything the generated data depends on."""
        raw = tomllib.loads(self.text)
        keys = ("seed", "model", "simulation", "dose", "covariates", "observables", "population")
        content = json.dumps({key: raw.get(key) for key in keys}, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:10]


@dataclass(frozen=True)
class LearningConfig:
    """The network and its training, read from a file of `configs/networks/` with `read_learning_config`.

    Attributes:
        name: Name of the setup, the directory of its runs below the data.
        network: Hidden layers of the network.
        training: Settings of the training.
        text: The text of the file, copied into every run.
    """

    name: str
    network: NetworkConfig
    training: TrainingConfig
    text: str


def check_output(output: str) -> str:
    """The output form, checked.

    Raises:
        ConfigError: The output form does not exist.
    """
    if output not in OUTPUT_FORMS:
        raise ConfigError(f"output must be one of {OUTPUT_FORMS}, not {output!r}")
    return output


def check_variant(variant: str) -> str:
    """The variant, checked: how the network is used, not part of the network file.

    Raises:
        ConfigError: The variant does not exist.
    """
    if variant not in VARIANTS:
        raise ConfigError(f"variant must be one of {VARIANTS}, not {variant!r}")
    return variant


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
    text = path.read_text()
    raw = tomllib.loads(text)
    try:
        simulation, population = raw["simulation"], raw["population"]
        times = _times(simulation["times"])
        if len(times) < 2 or any(b <= a for a, b in itertools.pairwise(times)):
            raise ConfigError("[simulation] times must be at least two increasing values")
        observables = {
            name: Observable(proportional=float(table["proportional"]), additive=float(table["additive"]))
            for name, table in raw["observables"].items()
        }
        if not observables:
            raise ConfigError("[observables] needs at least one observable")
        if any(
            o.proportional < 0 or o.additive < 0 or o.proportional + o.additive == 0
            for o in observables.values()
        ):
            raise ConfigError("[observables] noise must be non-negative and not zero")
        config = DataConfig(
            name=str(raw["name"]),
            seed=int(raw["seed"]),
            model=_model(raw["model"], str(raw["name"]), path.parent),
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
            validation_fraction=_fraction(
                population["validation_fraction"], "[population] validation_fraction"
            ),
            missing_fraction=_fraction(
                population.get("missing_fraction", 0.0), "[population] missing_fraction"
            ),
            text=text,
        )
    except KeyError as error:
        raise ConfigError(f"{path.name}: missing {error}") from error
    if config.n_subjects < 2 or config.simulation_batch_size < 1:
        raise ConfigError("[population] n_subjects must be at least 2 and [simulation] batch_size at least 1")
    if config.dose_target in config.covariates:
        raise ConfigError(f"{config.dose_target!r} is the dose target and cannot be a covariate")
    return config


def read_learning_config(path: Path) -> LearningConfig:
    """Reads and checks a file of `configs/networks/`: the network and its training.

    Raises:
        ConfigError: A table or key is missing or has a value which cannot be used.
    """
    path = Path(path)
    text = path.read_text()
    raw = tomllib.loads(text)
    try:
        network, training = raw["network"], raw["training"]
        if network["activation"] not in ACTIVATIONS:
            raise ConfigError(f"[network] activation must be one of {ACTIVATIONS}")
        if int(network.get("basis_functions", 12)) < 4:
            raise ConfigError("[network] basis_functions must be at least 4 (cubic splines)")
        if training.get("loss", "nll") not in LOSSES:
            raise ConfigError(f"[training] loss must be one of {LOSSES}")
        if float(training.get("weight_decay", 0.0)) < 0:
            raise ConfigError("[training] weight_decay must not be negative")
        if float(network.get("rtol", 1e-4)) <= 0 or float(network.get("atol", 1e-6)) <= 0:
            raise ConfigError("[network] rtol and atol must be positive")
        if int(network.get("max_steps", 4096)) < 1:
            raise ConfigError("[network] max_steps must be at least 1")
        if int(network.get("latent_size", 8)) < 1:
            raise ConfigError("[network] latent_size must be at least 1")
        horizons = tuple(float(value) for value in training.get("horizons", (1.0,)))
        if not horizons or horizons[-1] != 1.0 or any(value <= 0 for value in horizons):
            raise ConfigError("[training] horizons must end with 1 and be positive")
        if any(b <= a for a, b in itertools.pairwise(horizons)):
            raise ConfigError("[training] horizons must increase")
        return LearningConfig(
            name=str(raw["name"]),
            network=NetworkConfig(
                width=int(network["width"]),
                depth=int(network["depth"]),
                activation=str(network["activation"]),
                basis_functions=int(network.get("basis_functions", 12)),
                time_input=bool(network.get("time_input", True)),
                rtol=float(network.get("rtol", 1e-4)),
                atol=float(network.get("atol", 1e-6)),
                max_steps=int(network.get("max_steps", 4096)),
                latent_size=int(network.get("latent_size", 8)),
            ),
            training=TrainingConfig(
                batch_size=int(training["batch_size"]),
                adam_steps=int(training["adam_steps"]),
                learning_rate=float(training["learning_rate"]),
                lbfgs_steps=int(training["lbfgs_steps"]),
                eval_every=int(training["eval_every"]),
                loss=str(training.get("loss", "nll")),
                weight_decay=float(training.get("weight_decay", 0.0)),
                horizons=horizons,
                seed=int(training["seed"]) if "seed" in training else None,
            ),
            text=text,
        )
    except KeyError as error:
        raise ConfigError(f"{path.name}: missing {error}") from error
