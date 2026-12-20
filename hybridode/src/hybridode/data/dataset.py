"""The panel: many patients with one time course each, split by patient into training, validation and test."""

from dataclasses import dataclass, replace

import numpy as np

from hybridode.data.config import DataConfig, initial_columns
from hybridode.data.population import sample_population
from hybridode.data.simulate import add_noise, panel_model, simulate_panel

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
class Panel:
    """Measurements of a panel of patients at common sampling times.

    Attributes:
        times: Sampling times `(n_times,)`.
        x: Dose and covariates of the patients `(n_subjects, n_inputs)`.
        y: Measurements `(n_subjects, n_times, n_observables)`.
        y_clean: The simulated values without noise, of the shape of `y`.
        mask: Which measurements exist, of the shape of `y`.
        split: The part of every patient `(n_subjects,)`: `train`, `valid` or `test`.
        x_names: Names of the columns of `x`.
        y_names: Names of the observables.
        log_x: Which columns of `x` the network sees as logarithm.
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

    @property
    def initial_columns(self) -> tuple[int, ...]:
        """For each observable the column of `x` which is its initial value, `-1` where there is none."""
        return initial_columns(self.x_names, self.y_names)

    def subset(self, split: str) -> "Panel":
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


def generate_panel(config: DataConfig) -> Panel:
    """Samples the patients of a case, simulates them and adds the noise."""
    x = sample_population(config, rng(config, STREAM_POPULATION))
    y_clean = simulate_panel(panel_model(config), config, x)
    y, mask = add_noise(y_clean, config, rng(config, STREAM_NOISE))
    return Panel(
        times=np.asarray(config.times),
        x=x,
        y=y,
        y_clean=y_clean,
        mask=mask,
        split=split_subjects(
            config.n_subjects, config.validation_fraction, config.test_fraction, rng(config, STREAM_SPLIT)
        ),
        x_names=config.subject_inputs,
        y_names=tuple(config.observables),
        log_x=tuple(distribution.log for distribution in config.subject_distributions),
    )


def population_scale(config: DataConfig) -> np.ndarray:
    """The standard deviation of the simulated values without noise in the population, per observable.

    It is the spread of the curves over the patients of the population and the sampling times, the
    denominator of the normalized error and of R2, so that a number does not depend on which patients
    happen to be in a part of the split. It comes from a reference sample of `N_REFERENCE` patients drawn
    from the same population with a random stream of its own, which is no patient of the panel, so it is
    the population value up to a small sampling error; the true population is only known for simulated data.
    """
    x = sample_population(replace(config, n_subjects=N_REFERENCE), rng(config, STREAM_REFERENCE))
    y = simulate_panel(panel_model(config), config, x)
    return y.reshape(-1, y.shape[-1]).std(axis=0)
