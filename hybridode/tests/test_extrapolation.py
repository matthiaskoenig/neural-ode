"""The error beyond the sampling window: the horizon, the truth and the cells which stay empty."""

import dataclasses
import re
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import ConfigError, DataConfig, read_data_config
from hybridode.data.dataset import SyntheticData, population_scale
from hybridode.data.simulate import mechanistic_model
from hybridode.evaluation.extrapolation import extrapolation_metrics, extrapolation_times
from hybridode.evaluation.protocol import read_protocol
from hybridode.setup.variants.a_mechanistic import MechanisticModel


class _Scaled:
    """A predictor which is the truth times a factor, so that the error beyond the window is known."""

    def __init__(self, model: MechanisticModel, factor: float, output: str = "b_simple_nn") -> None:
        self.model, self.factor, self.output = model, factor, output

    def predict(self, times: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        return self.factor * self.model.predict(times, x)


@pytest.fixture(scope="module")
def truth_model(small_config: DataConfig, small_synthetic: SyntheticData) -> MechanisticModel:
    return MechanisticModel.create(small_config, small_synthetic, {})


def _with_stop(small_data: Path, tmp_path: Path, stop: float) -> DataConfig:
    path = tmp_path / "data.toml"
    path.write_text(small_data.read_text() + f"\n[extrapolation]\nstop = {stop}\n")
    return read_data_config(path)


def test_the_horizon_is_the_window_length_again_unless_the_data_file_says_otherwise(
    small_config: DataConfig, small_data: Path, tmp_path: Path
) -> None:
    protocol = read_protocol()
    beyond = extrapolation_times(small_config, protocol)
    assert len(beyond) == protocol.layer2.extrapolation_points
    assert beyond[0] > small_config.times[-1]
    assert beyond[-1] == pytest.approx(2 * small_config.times[-1] - small_config.times[0])
    assert small_config.extrapolation_stop is None
    longer = _with_stop(small_data, tmp_path, 400.0)
    assert longer.extrapolation_stop == 400.0
    assert extrapolation_times(longer, protocol)[-1] == pytest.approx(400.0)


def test_a_horizon_inside_the_window_is_refused(small_data: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="after the last sampling time"):
        _with_stop(small_data, tmp_path, 100.0)


def test_the_error_beyond_the_window_is_zero_for_the_truth_and_known_for_a_scaled_truth(
    small_config: DataConfig, small_synthetic: SyntheticData, truth_model: MechanisticModel
) -> None:
    test = small_synthetic.subset("test")
    scale = population_scale(small_config)
    protocol = read_protocol()
    generator = mechanistic_model(small_config)
    exact = extrapolation_metrics(truth_model, small_config, generator, test, scale, protocol)
    assert set(exact) == set(test.y_names)
    biased = extrapolation_metrics(_Scaled(truth_model, 1.5), small_config, generator, test, scale, protocol)
    times = np.concatenate([test.times, extrapolation_times(small_config, protocol)])
    simulated = np.asarray(truth_model.predict(jnp.asarray(times), jnp.asarray(test.x)))[:, len(test.times) :]
    for k, name in enumerate(test.y_names):
        size = np.sqrt(np.mean(simulated[..., k] ** 2))
        # the solver of the predictor is looser than the one which made the data
        assert exact[name]["rmse_extrap"] < 1e-2 * size
        assert biased[name]["rmse_extrap"] == pytest.approx(0.5 * size, rel=2e-2)
        assert biased[name]["nrmse_extrap"] == pytest.approx(0.5 * size / scale[k], rel=2e-2)


def test_the_spline_and_a_missing_model_file_have_no_extrapolation(
    small_config: DataConfig, small_synthetic: SyntheticData, truth_model: MechanisticModel
) -> None:
    test = small_synthetic.subset("test")
    scale = population_scale(small_config)
    protocol = read_protocol()
    spline = _Scaled(truth_model, 1.0, "c_spline")
    for network, generator in ((spline, mechanistic_model(small_config)), (truth_model, None)):
        empty = extrapolation_metrics(network, small_config, generator, test, scale, protocol)
        assert all(np.isnan(value) for errors in empty.values() for value in errors.values())


def test_the_key_is_no_part_of_the_dataset(
    small_config: DataConfig, small_data: Path, tmp_path: Path
) -> None:
    """Where the horizon of the evaluation ends changes no data: the hash stays."""
    longer = _with_stop(small_data, tmp_path, 400.0)
    assert dataclasses.replace(longer).data_hash() == small_config.data_hash()
    assert re.search(r"\[extrapolation\]", longer.text)
