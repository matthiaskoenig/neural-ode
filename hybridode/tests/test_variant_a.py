"""Variant A of `setup/variants/`: one simulation for `SyntheticData` and `FitData`, the weights."""

import dataclasses

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.data.config import DataConfig, read_data_config, with_vary_parameters
from hybridode.data.dataset import SyntheticData, generate_data
from hybridode.data.fitdata import from_synthetic
from hybridode.data.simulate import mechanistic_model
from hybridode.setup.blocks.weights import count_weights
from hybridode.setup.variants import REGISTRY, build
from hybridode.setup.variants.a_mechanistic import (
    MechanisticModel,
    Predictor,
    column_code,
    simulate_columns,
    solver_settings,
)

from .conftest import write_data


@pytest.fixture(scope="module")
def amount_config(tmp_path_factory: pytest.TempPathFactory) -> DataConfig:
    """The absorption case which also observes `C_amount`, a state of the model which is no output."""
    path = write_data(tmp_path_factory.mktemp("amount"), n_subjects=12, times=[0.0, 5.0, 10.0, 20.0])
    path.write_text(
        path.read_text() + '\n[observables.C_amount]\nrole = "state"\nproportional = 0.05\nadditive = 0.01\n'
    )
    return read_data_config(path)


def test_the_predictor_reads_a_state_which_is_no_output(amount_config: DataConfig) -> None:
    """`Predictor` used to read `module.OUTPUTS` only and failed at a quantity such as `<id>_amount`."""
    model = mechanistic_model(amount_config)
    assert "C_amount" in model.module.STATES and "C_amount" not in model.module.OUTPUTS
    synthetic = generate_data(amount_config)
    data = from_synthetic(synthetic, amount_config, kinds={"train": "training"})
    predictor = Predictor(model, data, solver_settings(amount_config.numerics))
    prediction = np.asarray(predictor())
    assert prediction.shape == (len(data),) and np.isfinite(prediction).all()
    # the amount is the concentration times the volume of the plasma
    volume = float(model.p[model.module.INPUTS.index("Vplasma")])
    times = jnp.asarray([0.0, 5.0, 10.0])
    columns = [column_code(model.module, name) for name in ("C", "C_amount")]
    values = simulate_columns(
        model.module, model.p, times, {}, solver_settings(amount_config.numerics), columns
    )
    np.testing.assert_allclose(values[:, 1], values[:, 0] * volume, rtol=1e-6)


def test_the_synthetic_and_the_data_are_the_same_simulation(amount_config: DataConfig) -> None:
    """A model of the synthetic data and a `Predictor` of their `FitData` agree at every measured point."""
    synthetic = generate_data(dataclasses.replace(amount_config, regime="noise_free"))
    model = MechanisticModel.create(amount_config, synthetic, {})
    curves = np.asarray(model.predict(jnp.asarray(synthetic.times), jnp.asarray(synthetic.x)))
    np.testing.assert_allclose(curves, synthetic.y_clean, rtol=1e-4, atol=1e-8)


def test_the_weights_are_the_fitted_parameters_only(
    small_config: DataConfig, small_synthetic: SyntheticData
) -> None:
    model = MechanisticModel.create(small_config, small_synthetic, {"ka": 0.05, "CL": 0.3})
    assert count_weights(model) == 2
    assert isinstance(model.p_fixed, np.ndarray)
    # the fitted values are in their places in the inputs of the model
    inputs = list(model.module.INPUTS)
    assert float(model.p[inputs.index("ka")]) == 0.05 and float(model.p[inputs.index("CL")]) == 0.3


def test_a_model_without_fitted_parameters_has_no_weights_and_a_gradient(
    small_config: DataConfig, small_synthetic: SyntheticData
) -> None:
    model = MechanisticModel.create(small_config, small_synthetic, {})
    times, x = jnp.asarray(small_synthetic.times), jnp.asarray(small_synthetic.x[:3])
    gradient = eqx.filter_grad(lambda m: jnp.mean(m.predict(times, x)))(model)
    assert gradient.p_fit.shape == (0,)


def test_a_fitted_parameter_which_is_a_column_is_an_error(small_config: DataConfig) -> None:
    """With `vary_parameters` the parameters are columns of the data: they are inputs, not fitted."""
    varying = with_vary_parameters(small_config, True)
    synthetic = generate_data(varying)
    assert "CL" in synthetic.x_names
    with pytest.raises(ValueError, match="columns of the synthetic data"):
        MechanisticModel.create(varying, synthetic, {"CL": 0.3})


def test_the_registry_declares_what_each_variant_is() -> None:
    assert list(REGISTRY) == ["a_mechanistic", "b_simple_nn", "c_spline", "d_neural_ode", "e_latent_ode"]
    assert {spec.id for spec in REGISTRY.values() if spec.uses_solver} == {
        "a_mechanistic",
        "d_neural_ode",
        "e_latent_ode",
    }
    assert [spec.id for spec in REGISTRY.values() if not spec.can_extrapolate] == ["c_spline"]
    assert [spec.id for spec in REGISTRY.values() if spec.trained] == [
        "b_simple_nn",
        "c_spline",
        "d_neural_ode",
        "e_latent_ode",
    ]
    assert all(len(spec.facts) == 3 for spec in REGISTRY.values())


def test_the_build_of_a_starts_at_the_values_of_the_model(
    small_config: DataConfig, small_synthetic: SyntheticData
) -> None:
    model = build(small_config, None, small_synthetic, "a_mechanistic")
    assert model.error is None and model.predictor.output == "a_mechanistic"
    reference = mechanistic_model(small_config)
    expected = [float(reference.p[reference.module.INPUTS.index(n)]) for n in small_config.fit_parameters]
    np.testing.assert_allclose(np.asarray(model.predictor.p_fit), expected)
