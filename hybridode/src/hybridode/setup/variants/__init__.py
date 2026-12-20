"""The models of the variants: the network of each and the error model of the measurements."""

from hybridode.data.config import DataConfig
from hybridode.data.dataset import Panel
from hybridode.setup.config import LearningConfig, check_trained
from hybridode.setup.variants import b_simple_nn, d_neural_ode, e_latent_ode

#: the model of any variant: a network with `predict` and `scale_out`, and the error model
Surrogate = b_simple_nn.SimpleNNSurrogate | d_neural_ode.NeuralODESurrogate | e_latent_ode.LatentODESurrogate


def build(
    data: DataConfig,
    learning: LearningConfig,
    panel: Panel,
    variant: str = "b_simple_nn",
) -> Surrogate:
    """The untrained model of a run, with the initial weights of the training seed.

    The same network file serves every variant: it describes the network and its
    training, and `variant` says how the network is used.

    Args:
        data: What is learned.
        learning: The network and its training.
        panel: The data, which the scaling of the network is fitted to.
        variant: How the network is used, one of `config.TRAINED`.

    Raises:
        ConfigError: The variant does not exist or has no network (`a_mechanistic`).
    """
    checked = check_trained(variant)
    if checked == "d_neural_ode":
        return d_neural_ode.build(data, learning, panel)
    if checked == "e_latent_ode":
        return e_latent_ode.build(data, learning, panel)
    return b_simple_nn.build(data, learning, panel, checked)
