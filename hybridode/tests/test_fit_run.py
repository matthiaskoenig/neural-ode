"""The run of variant A on Lotka-Volterra: the rates fitted, or all known inputs and nothing to fit."""

import json

import numpy as np

from hybridode.data.config import DataConfig, with_vary_parameters
from hybridode.setup.io.load import load
from hybridode.setup.io.runs import COVARIANCE_FILE
from hybridode.tuning.fitting.run import fit_run, reference_run


def test_with_the_rates_fitted_the_parameters_are_reconstructed(lotka_config: DataConfig) -> None:
    assert not lotka_config.vary_parameters and len(lotka_config.fit_parameters) == 4
    run = fit_run(lotka_config, n_starts=2, max_iterations=20)
    record = json.loads((run / "run.json").read_text())["fit"]
    assert set(record["estimates"]) == set(lotka_config.fit_parameters) and record["starts"] == 2
    assert (run / COVARIANCE_FILE).is_file() and (run / "validation.json").is_file()
    _, learning, _, model = load(run)
    assert learning is None and model.predictor.p_fit.shape == (4,)
    np.testing.assert_allclose(
        np.asarray(model.predictor.p_fit), [record["estimates"][n] for n in lotka_config.fit_parameters]
    )


def test_with_the_rates_as_inputs_there_is_nothing_to_fit_and_a_reference_run_is_written(
    lotka_config: DataConfig,
) -> None:
    """No multistart: the model with the known inputs of the trajectories, validated as it is."""
    varying = with_vary_parameters(lotka_config, True)
    assert not varying.fit_parameters
    run = fit_run(varying)
    record = json.loads((run / "run.json").read_text())["fit"]
    assert record["estimates"] == {} and record["starts"] == 0 and record["recovery"] is None
    assert (run / "validation.json").is_file() and not (run / COVARIANCE_FILE).exists()
    _, _, synthetic, model = load(run)
    assert model.predictor.p_fit.shape == (0,)
    # the known inputs are columns of the patients: the model reproduces the simulation of the data
    predicted = np.asarray(model.predictor.predict(synthetic.times, synthetic.x))
    np.testing.assert_allclose(predicted, synthetic.y_clean, rtol=1e-3, atol=1e-6)


def test_the_reference_run_is_not_fitted_even_where_the_rates_could_be(lotka_config: DataConfig) -> None:
    """The model with its values in the SBML file, whatever `vary_parameters` says: nothing is fitted."""
    assert not lotka_config.vary_parameters and len(lotka_config.fit_parameters) == 4
    run = reference_run(lotka_config)
    record = json.loads((run / "run.json").read_text())["fit"]
    assert record["estimates"] == {} and record["starts"] == 0 and record["recovery"] is None
    assert not (run / COVARIANCE_FILE).exists()
    _, _, synthetic, model = load(run)
    # the weights are the values of the model for the rates, which no column of the patients holds
    np.testing.assert_allclose(np.asarray(model.predictor.p_fit), [1.3, 0.9, 0.8, 1.8])
    predicted = np.asarray(model.predictor.predict(synthetic.times, synthetic.x))
    np.testing.assert_allclose(predicted, synthetic.y_clean, rtol=1e-3, atol=1e-6)
