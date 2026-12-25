"""The Lotka-Volterra bench: the SBML model through `sbml2jax` against the ODE solved by scipy."""

import numpy as np
from scipy.integrate import solve_ivp

from hybridode.data.config import read_data_config, with_vary_parameters
from hybridode.data.simulate import mechanistic_model, simulate_data

from .conftest import DATA

ALPHA, BETA, GAMMA, DELTA = 1.3, 0.9, 0.8, 1.8


def _varying():
    """The case with the four rates as inputs of every trajectory, after the initial values."""
    return with_vary_parameters(read_data_config(DATA / "lotka_volterra.toml"), True)


def test_the_sbml_model_is_the_lotka_volterra_system() -> None:
    config = _varying()
    reference_rates = [ALPHA, BETA, GAMMA, DELTA]
    initial = np.asarray([[1.5, 2.0], [0.9, 1.0], [2.8, 2.4]])
    inputs = np.hstack([initial, np.tile(reference_rates, (3, 1))])
    simulated = simulate_data(mechanistic_model(config), config, inputs)

    def field(_: float, y: np.ndarray) -> list[float]:
        return [ALPHA * y[0] - BETA * y[0] * y[1], GAMMA * y[0] * y[1] - DELTA * y[1]]

    for row, start in enumerate(initial):
        reference = solve_ivp(
            field, (0, config.times[-1]), start, t_eval=config.times, rtol=1e-10, atol=1e-12
        ).y.T
        np.testing.assert_allclose(simulated[row], reference, rtol=1e-5, atol=1e-6)


def test_the_rates_of_a_trajectory_are_its_parameters() -> None:
    """With `vary_parameters` every rate varies between the trajectories: a higher birth rate grows faster."""
    config = _varying()
    slow = [1.0, 1.0, 0.5, BETA, GAMMA, DELTA]
    fast = [1.0, 1.0, 2.5, BETA, GAMMA, DELTA]
    simulated = simulate_data(mechanistic_model(config), config, np.asarray([slow, fast]))
    assert simulated[1, 1, 0] > simulated[0, 1, 0] > 0 and np.isfinite(simulated).all()


def test_the_rates_are_the_same_for_every_trajectory_unless_they_vary() -> None:
    config = read_data_config(DATA / "lotka_volterra.toml")
    assert config.input_names == ("y1", "y2") and tuple(config.fit_parameters) == tuple(config.parameters)
    # the trajectories start from their own initial values and all follow the rates of the model
    inputs = np.asarray([[1.2, 1.7], [2.5, 0.9]])
    simulated = simulate_data(mechanistic_model(config), config, inputs)
    np.testing.assert_allclose(simulated[:, 0, :], inputs, rtol=1e-9)
    assert (simulated[0] != simulated[1]).any()


def test_the_first_inputs_of_a_trajectory_are_its_initial_values() -> None:
    config = _varying()
    assert config.input_names == ("y1", "y2", "alpha", "beta", "gamma", "delta")
    assert tuple(config.initial) == ("y1", "y2") and tuple(config.observables) == ("y1", "y2")
    assert len(config.times) == 81
    inputs = np.asarray([[1.2, 1.7, ALPHA, BETA, GAMMA, DELTA], [2.5, 0.9, 1.0, 0.5, 0.4, 2.0]])
    simulated = simulate_data(mechanistic_model(config), config, inputs)
    np.testing.assert_allclose(simulated[:, 0, :], inputs[:, :2], rtol=1e-9)
