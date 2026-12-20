"""The LatentODE-Surrogate (variant E): an ODE on a latent state learns the panel.

No hybrid model: the three networks and the error model of the measurements, as in
the other surrogates. The curve comes from the solver, so any time can be asked for.
"""

import equinox as eqx
import jax

from hybridode.data.config import DataConfig
from hybridode.data.dataset import Panel
from hybridode.setup.config import LearningConfig
from hybridode.setup.error_model import ErrorModel, error_model
from hybridode.setup.nn.latent_ode import LatentODE
from hybridode.tuning.seeds import training_seed


class LatentODESurrogate(eqx.Module):
    """What is trained in the LatentODE-Surrogate: the three networks and the error model."""

    network: LatentODE
    error: ErrorModel


def build(data: DataConfig, learning: LearningConfig, panel: Panel) -> LatentODESurrogate:
    """The untrained model of a run, with the initial weights of the training seed."""
    network = LatentODE.create(
        panel, learning.network, jax.random.PRNGKey(training_seed(data, learning)), data.numerics
    )
    return LatentODESurrogate(network=network, error=error_model(data, learning, network.scale_out.scale))
