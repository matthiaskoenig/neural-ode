"""Simulated trajectories: the initial values and parameters which vary, sampled from the configuration."""

import numpy as np

from hybridode.data.config import DataConfig, Distribution


def sample(distribution: Distribution, n: int, rng: np.random.Generator) -> np.ndarray:
    """`n` values of a distribution."""
    if distribution.kind == "choice":
        return rng.choice(np.asarray(distribution.values), size=n)
    if distribution.kind == "loguniform":
        return np.exp(rng.uniform(np.log(distribution.low), np.log(distribution.high), size=n))
    return rng.uniform(distribution.low, distribution.high, size=n)


def sample_population(config: DataConfig, rng: np.random.Generator) -> np.ndarray:
    """The trajectories of a case.

    Returns:
        Array of shape `(n_subjects, len(config.input_names))`: the varying initial values `u0`,
        then the varying parameters `p`, of every trajectory, in the order of `config.input_names`.
    """
    columns = [sample(distribution, config.n_subjects, rng) for distribution in config.input_distributions]
    return np.stack(columns, axis=1)
