"""The models of the variants, one module each, and the registry of what each variant is."""

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.setup.config import VARIANTS, LearningConfig, check_variant
from hybridode.setup.variants import a_mechanistic, b_simple_nn, c_spline, d_neural_ode, e_latent_ode
from hybridode.setup.variants.base import TrainedModel, VariantSpec

#: what every variant declares about itself, by variant id
REGISTRY: dict[str, VariantSpec] = {
    spec.id: spec
    for spec in (a_mechanistic.SPEC, b_simple_nn.SPEC, c_spline.SPEC, d_neural_ode.SPEC, e_latent_ode.SPEC)
}
#: the variant which is fitted, not trained: the reference of every other
MECHANISTIC: str = next(name for name, spec in REGISTRY.items() if spec.role == "mechanistic")
#: the variants in which a network replaces the mechanistic model
SURROGATES: tuple[str, ...] = tuple(name for name, spec in REGISTRY.items() if spec.role == "surrogate")
#: the variants of the thesis which are not implemented yet, the hybrids F to I
PLANNED: tuple[str, ...] = tuple(name for name in VARIANTS if name not in REGISTRY)


def build(
    data: DataConfig,
    learning: LearningConfig | None,
    synthetic: SyntheticData,
    variant: str = "b_simple_nn",
) -> TrainedModel:
    """The untrained model of a run, with the initial weights of the training seed (A: the SBML values).

    The same network file serves every variant: it describes the network and its
    training, and `variant` says how the network is used.

    Args:
        data: What is learned.
        learning: The network and its training.
        synthetic: The data, which the scaling of the network is fitted to.
        variant: One of `config.IMPLEMENTED`: how the network is used, or `a_mechanistic`.

    Raises:
        ConfigError: The variant does not exist or is not implemented.
    """
    return REGISTRY[check_variant(variant)].build(data, learning, synthetic)


__all__ = ["MECHANISTIC", "PLANNED", "REGISTRY", "SURROGATES", "TrainedModel", "VariantSpec", "build"]
