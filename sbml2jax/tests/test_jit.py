"""`simulate` under `jax.jit` and `jax.vmap` equals the eager simulation.

Work package 2 simulates many subjects and doses per training step, so the
simulation is compiled once and batched over inputs and doses.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sbml2jax.model import JaxModel, Segment, SolverSettings

from .conftest import ABSORPTION

TS = np.linspace(0.0, 24 * 60.0, 25)
SETTINGS = SolverSettings(rtol=1e-8, atol=1e-10)
RTOL, ATOL = 1e-6, 1e-12
#: ids of the absorption model: a parameter of the subject, the dose, the output
COVARIATE = "CL"
DOSE = "Agut"
OUTPUT = "C"


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> JaxModel:
    return JaxModel.from_sbml(ABSORPTION, tmp_path_factory.mktemp("absorption") / "absorption.py")


def simulate(model: JaxModel, clearance: jax.Array, dose: jax.Array) -> jax.Array:
    """Outputs of one subject: clearance and dose may be traced."""
    k = model.module.INPUTS.index(COVARIATE)
    subject = JaxModel(p=model.p.at[k].set(clearance), module=model.module)
    return subject.simulate(TS, [Segment(end=float(TS[-1]), changes={DOSE: dose})], SETTINGS)


def test_jit_equals_eager(model: JaxModel) -> None:
    eager = simulate(model, 0.1, 10.0)
    compiled = jax.jit(simulate)(model, 0.1, 10.0)
    np.testing.assert_allclose(compiled, eager, rtol=RTOL, atol=ATOL)


def test_vmap_equals_loop(model: JaxModel) -> None:
    clearances = jnp.asarray([0.05, 0.1, 0.2])
    doses = jnp.asarray([2.5, 10.0, 25.0])
    batched = jax.jit(jax.vmap(simulate, in_axes=(None, 0, 0)))(model, clearances, doses)
    assert batched.shape == (3, len(TS), len(model.module.OUTPUTS))
    for k in range(3):
        eager = simulate(model, float(clearances[k]), float(doses[k]))
        np.testing.assert_allclose(batched[k], eager, rtol=RTOL, atol=ATOL)


def test_compiled_once(model: JaxModel) -> None:
    traces = 0

    def counted(clearance: jax.Array, dose: jax.Array) -> jax.Array:
        nonlocal traces
        traces += 1
        return simulate(model, clearance, dose)

    f = jax.jit(counted)
    f(0.1, 5.0).block_until_ready()
    f(0.2, 20.0).block_until_ready()
    assert traces == 1


def test_gradient_under_jit(model: JaxModel) -> None:
    target = model.module.OUTPUTS.index(OUTPUT)

    def loss(m: JaxModel, dose: jax.Array) -> jax.Array:
        return jnp.mean(simulate(m, 0.1, dose)[:, target])

    eager = jax.grad(loss, argnums=(0, 1))(model, 10.0)
    compiled = jax.jit(jax.grad(loss, argnums=(0, 1)))(model, 10.0)
    np.testing.assert_allclose(compiled[0].p, eager[0].p, rtol=1e-5, atol=1e-14)
    np.testing.assert_allclose(compiled[1], eager[1], rtol=1e-5)
    assert float(compiled[1]) > 0, "a larger dose raises the mean concentration"


def test_traced_times(model: JaxModel) -> None:
    """Output times and segment ends may be traced: other times need no new compilation."""
    traces = []

    def run(ts: jax.Array) -> jax.Array:
        traces.append(1)
        return model.simulate(ts, [Segment(end=ts[-1], changes={DOSE: 10.0})], SETTINGS)

    compiled = jax.jit(run)
    for times in (TS, TS / 2):
        eager = model.simulate(times, [Segment(end=float(times[-1]), changes={DOSE: 10.0})], SETTINGS)
        np.testing.assert_allclose(compiled(jnp.asarray(times)), eager, rtol=RTOL, atol=ATOL)
    assert len(traces) == 1
    # a batch of patients with their own sampling times
    batch = jax.vmap(run)(jnp.stack([jnp.asarray(TS), jnp.asarray(TS / 2)]))
    np.testing.assert_allclose(batch[1], compiled(jnp.asarray(TS / 2)), rtol=RTOL, atol=ATOL)


def test_decreasing_times_raise(model: JaxModel) -> None:
    with pytest.raises(Exception, match="must not decrease"):
        model.simulate(jnp.asarray([0.0, 2.0, 1.0]))
