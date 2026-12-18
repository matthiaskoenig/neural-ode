"""The Lotka-Volterra bench: the SBML model through `sbml2jax` against the ODE solved by scipy."""

import numpy as np
from scipy.integrate import solve_ivp

from hybridode.data.config import read_data_config
from hybridode.data.simulate import panel_model, simulate_panel

from .conftest import DATA

ALPHA, BETA, GAMMA, DELTA = 1.3, 0.9, 0.8, 1.8


def test_the_sbml_model_is_the_lotka_volterra_system() -> None:
    config = read_data_config(DATA / "lotka_volterra.toml")
    inputs = np.asarray([[1.5, 2.0], [0.9, 1.0], [2.8, 2.4]])
    simulated = simulate_panel(panel_model(config), config, inputs)

    def field(_: float, y: np.ndarray) -> list[float]:
        return [ALPHA * y[0] - BETA * y[0] * y[1], GAMMA * y[0] * y[1] - DELTA * y[1]]

    for row, initial in enumerate(inputs):
        reference = solve_ivp(
            field, (0, config.times[-1]), initial, t_eval=config.times, rtol=1e-10, atol=1e-12
        ).y.T
        np.testing.assert_allclose(simulated[row], reference, rtol=1e-5, atol=1e-6)


def test_the_input_of_a_trajectory_is_its_initial_values() -> None:
    config = read_data_config(DATA / "lotka_volterra.toml")
    assert config.subject_inputs == ("y1", "y2")
    assert tuple(config.observables) == ("y1", "y2")
    assert len(config.times) == 21
    inputs = np.asarray([[1.2, 1.7], [2.5, 0.9]])
    simulated = simulate_panel(panel_model(config), config, inputs)
    np.testing.assert_allclose(simulated[:, 0, :], inputs, rtol=1e-9)
