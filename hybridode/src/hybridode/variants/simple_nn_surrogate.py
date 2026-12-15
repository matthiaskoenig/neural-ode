"""The SimpleNN-Surrogate: a plain network learns the panel which the mechanistic model simulates.

No hybrid model yet: the network and the error model of the measurements.
"""

import equinox as eqx
import jax

from hybridode.config import DataConfig, LearningConfig
from hybridode.data.dataset import Panel
from hybridode.mlcore.loss import ErrorModel
from hybridode.nn.simple_nn import SimpleNN
from hybridode.training.seeds import training_seed


class SimpleNNSurrogate(eqx.Module):
    """What is trained in the SimpleNN-Surrogate: the network and the error model of the measurements."""

    network: SimpleNN
    error: ErrorModel


def build(
    data: DataConfig, learning: LearningConfig, panel: Panel, output: str = "pointwise"
) -> SimpleNNSurrogate:
    """The untrained model of a run, with the initial weights of the training seed."""
    key = jax.random.PRNGKey(training_seed(data, learning))
    network = SimpleNN.create(panel, learning.network, key, output)
    return SimpleNNSurrogate(network=network, error=ErrorModel.create(network.scale_out.scale))
