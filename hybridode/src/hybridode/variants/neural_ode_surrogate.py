"""The NeuralODE-Surrogate (B1): a neural ODE on the observables learns the panel.

No hybrid model: the network and the error model of the measurements, as in the
SimpleNN-Surrogate. The curve comes from the solver, so any time can be asked for.
"""

import equinox as eqx
import jax

from hybridode.config import DataConfig, LearningConfig
from hybridode.data.dataset import Panel
from hybridode.mlcore.loss import ErrorModel
from hybridode.nn.neural_ode import NeuralODE
from hybridode.training.seeds import training_seed


class NeuralODESurrogate(eqx.Module):
    """What is trained in the NeuralODE-Surrogate: the network and the error model of the measurements."""

    network: NeuralODE
    error: ErrorModel


def build(data: DataConfig, learning: LearningConfig, panel: Panel) -> NeuralODESurrogate:
    """The untrained model of a run, with the initial weights of the training seed."""
    network = NeuralODE.create(panel, learning.network, jax.random.PRNGKey(training_seed(data, learning)))
    return NeuralODESurrogate(network=network, error=ErrorModel.create(network.scale_out.scale))
