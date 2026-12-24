"""`simulate_states` returns the ODE state vector and the constants.

Work package 2 needs the full state vector u(t) of a model, for a species its
amount and not its concentration, besides the outputs. The outputs of
`simulate` are `module.outputs` of these states and constants.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sbml2jax.model import JaxModel, Segment, SolverSettings

from .conftest import ABSORPTION
from .test_events import write_model

TS = np.linspace(0.0, 24 * 60.0, 25)
SETTINGS = SolverSettings(rtol=1e-8, atol=1e-10)
RTOL, ATOL = 1e-6, 1e-12
#: ids of the absorption model: the dose, a parameter of the subject, the compartment,
#: the state of the species in concentration (it depends on the parameter)
DOSE = "Agut"
COVARIATE = "CL"
VOLUME = "Vplasma"
AMOUNT = "C_amount"


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> JaxModel:
    return JaxModel.from_sbml(ABSORPTION, tmp_path_factory.mktemp("absorption") / "absorption.py")


def outputs(model: JaxModel, ts: np.ndarray, ys: jax.Array, cs: jax.Array) -> jax.Array:
    return jax.vmap(model.module.outputs)(jnp.asarray(ts), ys, cs)


def test_shapes_and_order(model: JaxModel) -> None:
    segments = [Segment(end=float(TS[-1]), changes={DOSE: 10.0})]
    ys, cs = model.simulate_states(TS, segments, SETTINGS)
    assert ys.shape == (len(TS), len(model.module.STATES))
    assert cs.shape == (len(TS), len(model.module.CONSTANTS))
    np.testing.assert_allclose(ys[0, model.module.STATES.index(DOSE)], 10.0)


def test_outputs_of_the_states_equal_simulate(model: JaxModel) -> None:
    segments = [Segment(end=float(TS[-1]), changes={DOSE: 10.0})]
    ys, cs = model.simulate_states(TS, segments, SETTINGS)
    np.testing.assert_array_equal(outputs(model, TS, ys, cs), model.simulate(TS, segments, SETTINGS))


def test_constants_changed_by_a_segment(model: JaxModel) -> None:
    """A segment which changes a constant: the outputs need the constants of each time."""
    middle = float(TS[len(TS) // 2])
    segments = [
        Segment(end=middle, changes={DOSE: 10.0}),
        Segment(end=float(TS[-1]), changes={COVARIATE: 0.5}),
    ]
    ys, cs = model.simulate_states(TS, segments, SETTINGS)
    column = cs[:, model.module.CONSTANTS.index(COVARIATE)]
    assert column[0] != 0.5
    np.testing.assert_allclose(column[TS >= middle], 0.5)
    np.testing.assert_array_equal(outputs(model, TS, ys, cs), model.simulate(TS, segments, SETTINGS))


def test_states_are_amounts(model: JaxModel) -> None:
    """The species in concentration is its amount; the amounts keep the dose."""
    segments = [Segment(end=float(TS[-1]), changes={DOSE: 10.0})]
    ys, cs = model.simulate_states(TS, segments, SETTINGS)
    names = [n for n in model.module.STATES if n.endswith("_amount")]
    assert names
    volume = cs[:, model.module.CONSTANTS.index(VOLUME)]
    out = model.simulate(TS, segments, SETTINGS)
    for name in names:
        concentration = out[:, model.module.OUTPUTS.index(name.removesuffix("_amount"))]
        amount = ys[:, model.module.STATES.index(name)]
        np.testing.assert_allclose(amount, concentration * volume, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(ys.sum(axis=1), 10.0, rtol=RTOL)


def test_states_with_events(tmp_path: Path) -> None:
    path = write_model(
        tmp_path / "dosing.xml",
        {"A": 0.0, "k": 0.5, "t_dose": 1.5, "D": 2.0},
        rate_rules={"A": "-k * A"},
        events=[{"trigger": "time >= t_dose", "assign": {"A": "A + D"}}],
    )
    dosing = JaxModel.from_sbml(path)
    ts = np.linspace(0.0, 5.0, 11)
    settings = SolverSettings(rtol=1e-10, atol=1e-12)
    ys, cs = dosing.simulate_states(ts, settings=settings)
    expected = np.where(ts >= 1.5, 2.0 * np.exp(-0.5 * (ts - 1.5)), 0.0)
    np.testing.assert_allclose(ys[:, dosing.module.STATES.index("A")], expected, rtol=1e-7, atol=1e-10)
    np.testing.assert_array_equal(outputs(dosing, ts, ys, cs), dosing.simulate(ts, settings=settings))


def test_jit_vmap_and_gradient(model: JaxModel) -> None:
    k = model.module.INPUTS.index(COVARIATE)

    def states(p: jax.Array, dose: jax.Array) -> jax.Array:
        subject = JaxModel(p=p, module=model.module)
        return subject.simulate_states(TS, [Segment(end=float(TS[-1]), changes={DOSE: dose})], SETTINGS)[0]

    doses = jnp.asarray([2.5, 10.0, 25.0])
    batched = jax.jit(jax.vmap(states, in_axes=(None, 0)))(model.p, doses)
    for j in range(len(doses)):
        np.testing.assert_allclose(batched[j], states(model.p, doses[j]), rtol=RTOL, atol=ATOL)

    def loss(p: jax.Array) -> jax.Array:
        return jnp.sum(states(p, jnp.asarray(10.0))[:, model.module.STATES.index(AMOUNT)])

    gradient = jax.grad(loss)(model.p)[k]
    step = 1e-6 * model.p[k]
    finite = (loss(model.p.at[k].add(step)) - loss(model.p.at[k].add(-step))) / (2 * step)
    assert np.isfinite(gradient) and gradient != 0.0
    np.testing.assert_allclose(gradient, finite, rtol=1e-4, atol=1e-10)
