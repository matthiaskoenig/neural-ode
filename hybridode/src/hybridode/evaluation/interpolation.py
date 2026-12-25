"""The error between the sampling times: what a model does where no measurement holds it.

The tables of a run hold the error at the measured points (domain `M`) and on the full sampling grid
(`G`), and the figure of a few test patients shows the curve in between. This is the same question as a
number: the prediction on a dense grid inside the sampling window, against the mechanistic model which
generated the data, at the new points only. A direct surrogate can interpolate the sampling times and
still swing between them; a model which solves an ODE cannot, and the two numbers say so.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
from sbml2jax.model import JaxModel

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.data.simulate import simulate_data
from hybridode.evaluation.protocol import Protocol
from hybridode.setup.blocks.metrics import nrmse, rmse


def dense_times(times: np.ndarray, subdivisions: int) -> np.ndarray:
    """The new interior times of the dense grid: every gap split into `subdivisions` parts.

    The sampling times themselves are not part of it, so the error there is the error between them and
    not a mixture of both grids.
    """
    times = np.asarray(times, dtype=float)
    offsets = np.arange(1, subdivisions) / subdivisions
    gaps = times[:-1, None] + offsets[None, :] * np.diff(times)[:, None]
    return gaps.reshape(-1)


def interpolation_metrics(
    network: object,
    data: DataConfig,
    model: JaxModel | None,
    part: SyntheticData,
    scale: np.ndarray,
    protocol: Protocol,
) -> dict[str, dict[str, float]]:
    """The error on the dense grid inside the sampling window against the truth, per observable.

    Args:
        network: The predictor, `predict(times, x)` and `output`.
        data: The data configuration, whose sampling times the grid refines.
        model: The mechanistic model which generated the data; without it there is no truth to compare to.
        part: The patients, one part of the split.
        scale: The spread of the population of each observable, which the normalized error relates to.
        protocol: `[layer2] dense_subdivisions`, how finely the gaps are split.

    Returns:
        `rmse_dense` and `nrmse_dense` of every observable of the synthetic data, `nan` where the model
        file is missing.
    """
    nothing = {"rmse_dense": float("nan"), "nrmse_dense": float("nan")}
    if model is None:
        return {name: dict(nothing) for name in part.y_names}
    interior = dense_times(part.times, protocol.layer2.dense_subdivisions)
    times = np.concatenate([[float(part.times[0])], interior])
    truth = simulate_data(model, dataclasses.replace(data, times=tuple(float(t) for t in times)), part.x)
    columns = [data.observable_names.index(name) for name in part.y_names]
    prediction = np.asarray(network.predict(jnp.asarray(times), jnp.asarray(part.x)))
    result = {}
    for k, column in enumerate(columns):
        error = prediction[:, 1:, k], truth[:, 1:, column]
        result[part.y_names[k]] = {
            "rmse_dense": rmse(*error),
            "nrmse_dense": nrmse(error[0], error[1], scale[k]),
        }
    return result
