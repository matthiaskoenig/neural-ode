"""Regression tests for the evaluation matrix and the fixed reference."""

import json
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import DataConfig, with_regime
from hybridode.data.dataset import SyntheticData
from hybridode.data.io import dataset
from hybridode.data.overview import system_overview
from hybridode.data.simulate import mechanistic_model
from hybridode.evaluation.evaluate import evaluate, find_mechanistic
from hybridode.evaluation.interpolation import dense_times, interpolation_metrics
from hybridode.evaluation.oscillation import cycle_metrics, invariant_metrics, lag_error
from hybridode.evaluation.protocol import default_protocol
from hybridode.evaluation.report import rows
from hybridode.reporting.summary_report import write_report
from hybridode.setup.variants.a_mechanistic import MechanisticModel
from hybridode.tuning.fitting.run import reference_run


def test_cycle_errors(lotka_synthetic: SyntheticData, lotka_config: DataConfig) -> None:
    """Compare period, lag, missing cycles and invalid orbits on a common grid."""
    times = np.arange(0, 20.01, 0.125)

    def curves(period: float, delay: float = 0.0) -> np.ndarray:
        return 2 + np.sin(2 * np.pi * (times[None, :, None] - np.array([0, delay])) / period)

    y = curves(4, 0.5)
    data = replace(lotka_synthetic, times=times, y_clean=y, x=lotka_synthetic.x[:1])
    pair = ("y1", "y2")
    assert cycle_metrics(y, data)["y1"]["period_rel_error"] == 0
    assert lag_error(y, data, pair) == 0
    assert cycle_metrics(curves(2), data)["y1"]["period_rel_error"] == pytest.approx(0.5)
    assert lag_error(curves(4, 1), data, pair) == pytest.approx(0.5)
    flat = cycle_metrics(np.ones_like(y), data)["y1"]
    assert flat["missing_peaks"] == 5 and np.isnan(flat["period_rel_error"])
    rates = {"alpha": 1.3, "beta": 0.9, "gamma": 0.8, "delta": 1.8}
    invariant = lotka_config.invariant
    assert invariant is not None and len(invariant.terms) == 4
    assert invariant_metrics(-y, data, invariant, rates)["invalid_orbit"] == 1
    assert invariant_metrics(y, data, invariant, rates)["orbit_median"] >= 0


def test_layers_and_solver_hash(lotka_config: DataConfig) -> None:
    """Only generator settings change the dataset. Noise-free point errors appear once."""
    data = with_regime(lotka_config, "noise_free")
    assert replace(data, generator_solver="Dopri5").data_hash() != data.data_hash()
    assert (
        replace(data, numerics=replace(data.numerics, mechanistic_solver="Dopri5")).data_hash()
        == data.data_hash()
    )
    protocol = default_protocol()
    keys = {metric.path[0]: metric.layer for metric in rows(protocol, True)}
    assert keys["rmse_truth"] == 2 and "rmse_data" not in keys
    assert keys["fold"] == 1 and keys["rmse_dense"] == 2
    system = {metric.key: metric for metric in rows(protocol, True, scope="system")}
    assert system["drift_p95"].layer == 3 and system["drift_p95"].domain == "G"
    assert "drift_p95" not in keys and "lag_error" in system
    assert "Prey population" in system_overview(data)


def test_reference_never_selected_as_fit(lotka_config: DataConfig, runs: Path) -> None:
    """The skill baseline requires fitted estimates."""
    run = reference_run(lotka_config)
    assert runs in run.parents
    assert find_mechanistic(lotka_config, json.loads((run / "run.json").read_text())) is None


@pytest.mark.parametrize("regime", ["noise_free", "noisy"])
def test_reference_reports(lotka_config: DataConfig, runs: Path, regime: str) -> None:
    """A synthetic reference neither estimates parameters nor fits an error model."""
    run = reference_run(with_regime(lotka_config, regime))
    evaluate(run)
    record = json.loads((run / "metrics.json").read_text())["evaluation"]
    info = record["information"]
    assert info["error_parameters"] == info["model_parameters"] == 0
    assert info["fixed_parameters"] == len(lotka_config.parameters)
    assert "k" not in info and "aic" not in info
    assert (record["uncertainty"] is None) == (regime == "noise_free")
    assert "AIC" not in (run / "metrics.tsv").read_text().splitlines()[0]
    write_report([run], directory=runs / "reports")
    for report in [run / "report.md", *list((runs / "reports").glob("*/report.md"))]:
        text = report.read_text()
        assert "AIC" not in text and "tmax" not in text


def test_a_failed_forward_solve_of_the_reference_raises(lotka_config: DataConfig, runs: Path) -> None:
    """A prediction of A which hits the step limit fails loudly instead of returning silent numbers.

    The data themselves are generated with the solver and the tolerances of `[simulation]`, which the
    step limit of `[numerics]` does not touch: only the prediction of the reference fails here.
    """
    data = replace(lotka_config, numerics=replace(lotka_config.numerics, max_steps=1))
    run = reference_run(lotka_config)
    assert runs in run.parents
    assert json.loads((run / "run.json").read_text())["mechanistic_solver"] == (
        lotka_config.numerics.mechanistic_solver
    )
    synthetic = dataset(data)
    model = MechanisticModel.create(data, synthetic, {}, mechanistic_model(data))
    times, x = jnp.asarray(synthetic.times), jnp.asarray(synthetic.x[:2])
    with pytest.raises(eqx.EquinoxRuntimeError):
        np.asarray(model.predict(times, x))


def test_interpolation_metrics_integrates_from_t0(lotka_config: DataConfig) -> None:
    """Domain D integrates from t0 rather than shifting u0 to the first interior point."""
    data = with_regime(lotka_config, "noise_free")
    synthetic = dataset(data)
    part = replace(synthetic.subset("test"), x=synthetic.subset("test").x[:2])
    generator = mechanistic_model(data)
    protocol = default_protocol()
    # Ground truth on [t0, *interior] starting at t0 = part.times[0]
    interior = dense_times(part.times, protocol.layer2.dense_subdivisions)
    full_times = np.concatenate([[float(part.times[0])], interior])
    ref_model = MechanisticModel.create(data, synthetic, {}, generator)
    exact_on_full = np.asarray(ref_model.predict(jnp.asarray(full_times), jnp.asarray(part.x)))

    class _ExactPredictor:
        output = "b_simple_nn"

        def predict(self, times: jnp.ndarray, _x: jnp.ndarray) -> jnp.ndarray:
            assert float(times[0]) == pytest.approx(float(part.times[0]))
            return jnp.asarray(exact_on_full)

    scale = np.ones(len(part.y_names))
    scores = interpolation_metrics(_ExactPredictor(), data, generator, part, scale, protocol)
    for name in part.y_names:
        assert scores[name]["rmse_dense"] < 1e-4
        assert scores[name]["nrmse_dense"] < 1e-4
