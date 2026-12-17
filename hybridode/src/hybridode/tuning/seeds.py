"""The seeds of the training: initial weights and batches."""

import numpy as np

from hybridode.data.config import DataConfig
from hybridode.data.dataset import STREAM_TRAINING, rng
from hybridode.setup.config import LearningConfig


def training_seed(data: DataConfig, learning: LearningConfig) -> int:
    """The seed of the initial weights and the batches: of the network file, else of the data."""
    return data.seed if learning.training.seed is None else learning.training.seed


def training_rng(data: DataConfig, learning: LearningConfig) -> np.random.Generator:
    """The random numbers of the batches of the training."""
    if learning.training.seed is None:
        return rng(data, STREAM_TRAINING)
    return np.random.default_rng([learning.training.seed, STREAM_TRAINING])
