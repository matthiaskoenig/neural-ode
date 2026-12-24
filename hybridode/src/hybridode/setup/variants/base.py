"""What every variant has in common: the trained model and the declaration of a variant."""

from collections.abc import Callable
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.setup.blocks.error_model import ErrorModel
from hybridode.setup.config import LearningConfig


class PredictorBase(eqx.Module):
    """What every predictor of a variant has in common: a start residual, which only some of them add.

    A predictor has `predict(times, x)`, `scale_out` (except the mechanistic model) and `output` (the id of
    its variant). The latent ODE has a penalty which holds its decoded start at the initial value
    (`start_error`); for every other predictor there is none, so the loss asks every predictor the same.
    """

    def start_error(self, x: jax.Array) -> jax.Array:  # noqa: ARG002
        """The residual of the start of the model, added to the loss: zero unless the variant has one."""
        return jnp.zeros(())


class TrainedModel(eqx.Module):
    """What is trained or fitted in a run: the predictor of the variant and the error model.

    Attributes:
        predictor: The model of the variant with `predict(times, x)`, `scale_out` and `output` (the id of
            the variant): a network of B to E, the ODE system with its fitted parameters of A.
        error: The error model of the measurements; `None` where it is not part of the model (variant A,
            whose error model is estimated from the residuals in the evaluation).
    """

    predictor: PredictorBase
    error: ErrorModel | None = None


@dataclass(frozen=True)
class VariantSpec:
    """Everything the other parts of the package know about one variant, declared where it is defined.

    Attributes:
        id: The variant id, e.g. `b_simple_nn`.
        role: `mechanistic` (the model itself), `surrogate` (a network replaces it) or `hybrid` (a network
            is part of it).
        trained: Whether weights are trained (A is fitted, which is no training).
        uses_solver: Whether an ODE is solved when the model predicts, so that the `[numerics]` of the data
            file and the horizons of the training apply.
        can_extrapolate: Whether the model predicts times after the last sampling time.
        config_keys: The keys of the network file, the training and the numerics which only this variant
            (and a few others) read, by `<table>.<key>`; a study of another variant must not sample them.
        facts: What the variant is, its structural change against the mechanistic model A and what its
            structure guarantees by construction (the three columns of the report).
        build: The untrained model of a run from the data, the learning configuration and the synthetic data.
        diagnostics: The figures of the evaluation which only this variant has: `field_check` (the learned
            field against the truth), `latent_inputs` (the latent start against the inputs).
    """

    id: str
    role: str
    trained: bool
    uses_solver: bool
    can_extrapolate: bool
    config_keys: tuple[str, ...]
    facts: tuple[str, str, str]
    build: Callable[[DataConfig, LearningConfig | None, SyntheticData], TrainedModel]
    diagnostics: tuple[str, ...] = ()
