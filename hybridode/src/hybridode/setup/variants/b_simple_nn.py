"""The SimpleNN-Surrogate, variants B and C: a plain network learns the simulated panel.

No hybrid model yet: the network and the error model of the measurements. B predicts the
observables at a time, C the coefficients of a spline over the time.
"""

import equinox as eqx
import jax

from hybridode.data.config import DataConfig
from hybridode.data.dataset import Panel
from hybridode.setup.config import LearningConfig
from hybridode.setup.error_model import ErrorModel, error_model
from hybridode.setup.nn.simple_nn import SimpleNN
from hybridode.tuning.seeds import training_seed


class SimpleNNSurrogate(eqx.Module):
    """What is trained in the SimpleNN-Surrogate: the network and the error model of the measurements."""

    network: SimpleNN
    error: ErrorModel


def build(
    data: DataConfig, learning: LearningConfig, panel: Panel, variant: str = "b_simple_nn"
) -> SimpleNNSurrogate:
    """The untrained model of variant B or C, with the initial weights of the training seed."""
    key = jax.random.PRNGKey(training_seed(data, learning))
    network = SimpleNN.create(panel, learning.network, key, variant)
    return SimpleNNSurrogate(network=network, error=error_model(data, learning, network.scale_out.scale))
