"""The models of the variants: the network of each and the error model of the measurements."""

from hybridode.data.config import DataConfig
from hybridode.data.dataset import Panel
from hybridode.setup.config import LearningConfig, check_variant
from hybridode.setup.variants import latent_ode_surrogate, neural_ode_surrogate, simple_nn_surrogate

#: the model of any variant: a network with `predict` and `scale_out`, and the error model
Surrogate = (
    simple_nn_surrogate.SimpleNNSurrogate
    | neural_ode_surrogate.NeuralODESurrogate
    | latent_ode_surrogate.LatentODESurrogate
)


def build(
    data: DataConfig,
    learning: LearningConfig,
    panel: Panel,
    variant: str = "simple_nn",
    output: str = "pointwise",
) -> Surrogate:
    """The untrained model of a run, with the initial weights of the training seed.

    The same network file serves every variant: it describes the network and its
    training, and `variant` says how the network is used.

    Args:
        data: What is learned.
        learning: The network and its training.
        panel: The data, which the scaling of the network is fitted to.
        variant: How the network is used, one of `config.VARIANTS`.
        output: The output form of the SimpleNN-Surrogate; the other variants have none.

    Raises:
        ConfigError: The variant does not exist.
    """
    checked = check_variant(variant)
    if checked == "neural_ode":
        return neural_ode_surrogate.build(data, learning, panel)
    if checked == "latent_ode":
        return latent_ode_surrogate.build(data, learning, panel)
    return simple_nn_surrogate.build(data, learning, panel, output)
