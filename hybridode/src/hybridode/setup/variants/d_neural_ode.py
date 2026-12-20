"""The NeuralODE-Surrogate (variant D): a neural ODE on the observables learns the panel.

No hybrid model: the network and the error model of the measurements, as in the
SimpleNN-Surrogate. The curve comes from the solver, so any time can be asked for.
"""

import equinox as eqx
import jax

from hybridode.data.config import DataConfig
from hybridode.data.dataset import Panel
from hybridode.setup.config import LearningConfig
from hybridode.setup.error_model import ErrorModel, error_model
from hybridode.setup.nn.neural_ode import NeuralODE
from hybridode.tuning.seeds import training_seed


class NeuralODESurrogate(eqx.Module):
    """What is trained in the NeuralODE-Surrogate: the network and the error model of the measurements."""

    network: NeuralODE
    error: ErrorModel


def build(data: DataConfig, learning: LearningConfig, panel: Panel) -> NeuralODESurrogate:
    """The untrained model of a run, with the initial weights of the training seed."""
    network = NeuralODE.create(
        panel, learning.network, jax.random.PRNGKey(training_seed(data, learning)), data.numerics
    )
    return NeuralODESurrogate(network=network, error=error_model(data, learning, network.scale_out.scale))
