"""The error beyond the sampling window: how far in time a model keeps the truth of simulated data."""

import dataclasses

import jax.numpy as jnp
import numpy as np
from sbml2jax.model import JaxModel

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.data.simulate import simulate_data
from hybridode.evaluation.protocol import Protocol
from hybridode.setup.blocks.metrics import nrmse, rmse
from hybridode.setup.variants import REGISTRY


def extrapolation_times(data: DataConfig, protocol: Protocol) -> np.ndarray:
    """The times beyond the sampling window at which the error is measured.

    They are equally spaced and end at `[extrapolation] stop` of the data file, by default the window
    length times the factor of the protocol beyond the last sampling time.
    """
    start, end = data.times[0], data.times[-1]
    stop = data.extrapolation_stop
    stop = end + protocol.layer2.extrapolation_factor * (end - start) if stop is None else stop
    return np.linspace(end, stop, protocol.layer2.extrapolation_points + 1)[1:]


def extrapolation_metrics(
    network: object,
    data: DataConfig,
    model: JaxModel | None,
    part: SyntheticData,
    scale: np.ndarray,
    protocol: Protocol,
) -> dict[str, dict[str, float]]:
    """The error of the prediction beyond the sampling window against the truth, per observable.

    The model predicts the window and the horizon in one go (an ODE is integrated through the window),
    the truth is the simulation of the mechanistic model on the same times; only the times beyond
    the window count.

    Args:
        network: The predictor, `predict(times, x)` and `output`.
        data: The data configuration; its `[extrapolation] stop` sets the end of the horizon.
        model: The mechanistic model which generated the data; without it there is no truth to compare to.
        part: The patients, one part of the split.
        scale: The spread of the population of each observable, which the normalized error relates to.
        protocol: The horizon.

    Returns:
        `rmse_extrap` and `nrmse_extrap` of every observable of the synthetic data, `nan` for a variant which
        cannot extrapolate (`VariantSpec.can_extrapolate`) and where the model file is missing.
    """
    nothing = {"rmse_extrap": float("nan"), "nrmse_extrap": float("nan")}
    if model is None or not REGISTRY[network.output].can_extrapolate:
        return {name: dict(nothing) for name in part.y_names}
    beyond = extrapolation_times(data, protocol)
    times = np.concatenate([part.times, beyond])
    truth = simulate_data(model, dataclasses.replace(data, times=tuple(float(t) for t in times)), part.x)
    columns = [data.observable_names.index(name) for name in part.y_names]
    prediction = np.asarray(network.predict(jnp.asarray(times), jnp.asarray(part.x)))
    window = len(part.times)
    result = {}
    for k, column in enumerate(columns):
        error = prediction[:, window:, k], truth[:, window:, column]
        result[part.y_names[k]] = {
            "rmse_extrap": rmse(*error),
            "nrmse_extrap": nrmse(error[0], error[1], scale[k]),
        }
    return result
