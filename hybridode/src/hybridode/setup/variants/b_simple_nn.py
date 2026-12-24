"""Variant B, `b_simple_nn`: a plain network from the time and the inputs of a patient to the observables.

No hybrid model: the network and the error model of the measurements. The time enters twice, linear and as
`log1p((time - start) / time_step)`, because a time course changes fast after the dose and slowly later.
(A third form, which mapped the inputs to the values at the sampling times, was removed: it was the worst form
on every observable.)
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.setup.blocks.error_model import error_model
from hybridode.setup.blocks.mlp import mlp
from hybridode.setup.blocks.scaling import Scaler, output_scaler
from hybridode.setup.config import LearningConfig, NetworkConfig, training_seed
from hybridode.setup.variants.base import PredictorBase, TrainedModel, VariantSpec


class SimpleNN(PredictorBase):
    """Maps the inputs of a patient and a time to all observables.

    Attributes:
        time_range: The first and the last sampling time.
        time_step: The smallest sampling interval, the unit of the logarithmic time.
        scale_in: Scaling of the features: the two time features and the inputs of the patient.
        network: The multilayer perceptron on the scaled features.
        scale_out: Scaling of the observables; the network predicts scaled values.
    """

    # static: not part of the saved weights
    time_range: tuple[float, float] = eqx.field(static=True)
    time_step: float
    scale_in: Scaler
    network: eqx.nn.MLP
    scale_out: Scaler

    @classmethod
    def create(cls, synthetic: SyntheticData, config: NetworkConfig, key: jax.Array) -> "SimpleNN":
        """A network with random weights, scaled to the training patients of the synthetic data."""
        train = synthetic.subset("train")
        time_step = float(np.min(np.diff(synthetic.times)))
        features = np.concatenate(
            [
                np.tile(_time_features(synthetic.times, time_step), (len(train.x), 1)),
                np.repeat(train.x, len(synthetic.times), axis=0),
            ],
            axis=1,
        )
        return cls(
            time_range=(float(synthetic.times[0]), float(synthetic.times[-1])),
            time_step=time_step,
            scale_in=Scaler.fit(features, (False, False, *synthetic.log_x)),
            network=mlp(
                features.shape[1],
                len(synthetic.y_names),
                config.width,
                config.depth,
                config.activation,
                key,
                last_scale=config.output_scale,
            ),
            scale_out=output_scaler(train),
        )

    @property
    def output(self) -> str:
        """The variant which this network is."""
        return "b_simple_nn"

    def __call__(self, time: jax.Array, x: jax.Array) -> jax.Array:
        """The observables `(n_observables,)` of a patient with the inputs `x` at one time."""
        log_time = jnp.log1p((time - self.time_range[0]) / self.time_step)
        features = jnp.concatenate([jnp.stack([time, log_time]), x])
        return self.scale_out.inverse(self.network(self.scale_in(features)))

    def predict(self, times: jax.Array, x: jax.Array) -> jax.Array:
        """The time courses `(n_subjects, n_times, n_observables)` of patients `(n_subjects, n_inputs)`."""
        return jax.vmap(lambda row: jax.vmap(lambda time: self(time, row))(times))(x)


def _time_features(times: np.ndarray, time_step: float) -> np.ndarray:
    return np.stack([times, np.log1p((times - times[0]) / time_step)], axis=1)


def build(data: DataConfig, learning: LearningConfig, synthetic: SyntheticData) -> TrainedModel:
    """The untrained model of variant B, with the initial weights of the training seed."""
    key = jax.random.PRNGKey(training_seed(data, learning))
    network = SimpleNN.create(synthetic, learning.network, key)
    return TrainedModel(predictor=network, error=error_model(data, learning, network.scale_out.scale))


SPEC = VariantSpec(
    id="b_simple_nn",
    role="surrogate",
    trained=True,
    uses_solver=False,
    can_extrapolate=True,
    config_keys=("network.output_scale",),
    facts=(
        "SimpleNN-Proxy, a multilayer perceptron from the time and the inputs of a patient to the "
        "observables",
        "the ODE and its solver are replaced by a direct map; there is no state and no solver",
        "none by construction: positivity, mass balance and monotonicity are only learned and are counted "
        "as violations in section 4",
    ),
    build=build,
)
