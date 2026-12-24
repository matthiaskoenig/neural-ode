"""The synthetic data: many patients with one time course each, split by patient into the three parts."""

from dataclasses import dataclass, replace

import numpy as np

from hybridode.data.config import ConfigError, DataConfig
from hybridode.data.population import sample_population
from hybridode.data.simulate import add_noise, mechanistic_model, simulate_data

#: the parts of the split: the network learns from the training patients, the model is chosen on the
#: validation patients, and only the final evaluation uses the test patients
TRAIN, VALID, TEST = "train", "valid", "test"
SPLITS = (TRAIN, VALID, TEST)

#: streams of the random numbers of a case, so that one does not shift another
STREAM_POPULATION, STREAM_NOISE, STREAM_SPLIT, STREAM_TRAINING, STREAM_REFERENCE = range(5)

#: patients of the reference sample which gives the spread of the population
N_REFERENCE = 5000


def rng(config: DataConfig, stream: int) -> np.random.Generator:
    """The random number generator of one stream of a case; the split has the seed of `[split]`."""
    return np.random.default_rng([config.split_seed if stream == STREAM_SPLIT else config.seed, stream])


@dataclass(frozen=True)
class SyntheticData:
    """Synthetic measurements of many trajectories at common sampling times.

    The columns of `x` are the initial values `u0` which vary between the trajectories, then the
    covariates `p_cov` and the parameters which vary (`vary_parameters`); `n_initial` of them are initial
    values.

    Attributes:
        times: Sampling times `(n_times,)`.
        x: Varying initial values and parameters of the trajectories `(n_subjects, n_inputs)`.
        y: Measurements `(n_subjects, n_times, n_observables)` of the measured observables, the full
            vector `(u, w)` or its projection `y`.
        y_clean: The simulated values without noise (the ground truth), of the shape of `y`.
        mask: Which measurements exist, of the shape of `y`.
        split: The part of every trajectory `(n_subjects,)`: `train`, `valid` or `test`.
        x_names: Names of the columns of `x`.
        y_names: Names of the measured observables.
        log_x: Which columns of `x` the network sees as logarithm.
        n_initial: How many of the first columns of `x` are initial values.
        u0: The exact values at the first time of the observables of the full vector, `(n_subjects,
            len(u0_names))`, also where the measurement is projected.
        u0_names: Names of the columns of `u0`.
    """

    times: np.ndarray
    x: np.ndarray
    y: np.ndarray
    y_clean: np.ndarray
    mask: np.ndarray
    split: np.ndarray
    x_names: tuple[str, ...]
    y_names: tuple[str, ...]
    log_x: tuple[bool, ...]
    n_initial: int
    u0: np.ndarray
    u0_names: tuple[str, ...]

    @property
    def initial_names(self) -> tuple[str, ...]:
        """Names of the initial values among the columns of `x`."""
        return self.x_names[: self.n_initial]

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Names of the parameters among the columns of `x`."""
        return self.x_names[self.n_initial :]

    def subset(self, split: str) -> "SyntheticData":
        """The patients of one part of the split: `train`, `valid` or `test`."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
        rows = self.split == split
        return replace(
            self,
            x=self.x[rows],
            y=self.y[rows],
            y_clean=self.y_clean[rows],
            mask=self.mask[rows],
            split=self.split[rows],
            u0=self.u0[rows],
        )


def split_subjects(
    n: int, validation_fraction: float, test_fraction: float, generator: np.random.Generator
) -> np.ndarray:
    """A random split by patient: `train`, `valid` or `test` for every patient.

    The fractions and the seed are the `[split]` of the data file, the same for every model of a case.

    At least one patient is in each part, so no patient contributes
    measurements to more than one.
    """
    n_test = min(max(round(n * test_fraction), 1), n - 2)
    n_validation = min(max(round(n * validation_fraction), 1), n - 1 - n_test)
    split = np.full(n, TRAIN, dtype="<U5")
    order = generator.permutation(n)
    split[order[:n_test]] = TEST
    split[order[n_test : n_test + n_validation]] = VALID
    return split


def generate_data(config: DataConfig) -> SyntheticData:
    """Samples the trajectories of a case, simulates them and adds the noise.

    Every observable is simulated; `y` and `y_clean` hold the measured ones (`config.measured_names`),
    `u0` the exact initial values of the full vector.

    Raises:
        ConfigError: The regime is `studies`, whose measurements are not simulated.
    """
    if config.regime == "studies":
        raise ConfigError('the regime "studies" has measurements of studies, no synthetic data')
    x = sample_population(config, rng(config, STREAM_POPULATION))
    simulated = simulate_data(mechanistic_model(config), config, x)
    y_clean = simulated[..., _columns(config, config.measured_names)]
    y, mask = add_noise(y_clean, config, rng(config, STREAM_NOISE))
    return SyntheticData(
        times=np.asarray(config.times),
        x=x,
        y=y,
        y_clean=y_clean,
        mask=mask,
        split=split_subjects(
            config.n_subjects, config.validation_fraction, config.test_fraction, rng(config, STREAM_SPLIT)
        ),
        x_names=config.input_names,
        y_names=config.measured_names,
        log_x=tuple(distribution.log for distribution in config.input_distributions),
        n_initial=len(config.initial),
        u0=simulated[:, 0, _columns(config, config.full_names)],
        u0_names=config.full_names,
    )


def _columns(config: DataConfig, names: tuple[str, ...]) -> list[int]:
    """The columns of a simulation (every observable of the file) of some of its observables."""
    return [config.observable_names.index(name) for name in names]


def population_scale(config: DataConfig) -> np.ndarray:
    """The population spread of the simulated values without noise, per measured observable.

    It is the spread of the curves over the patients of the population and the sampling times, the denominator
    of the normalized error and of R2, so that a number does not depend on which patients happen to be in a
    part of the split. It comes from a reference sample of `N_REFERENCE` patients drawn from the same
    population with a random stream of its own, which is no patient of the synthetic data, so it is the
    population value up to a small sampling error; the true population is only known for simulated data.
    """
    x = sample_population(replace(config, n_subjects=N_REFERENCE), rng(config, STREAM_REFERENCE))
    y = simulate_data(mechanistic_model(config), config, x)[..., _columns(config, config.measured_names)]
    return y.reshape(-1, y.shape[-1]).std(axis=0)
