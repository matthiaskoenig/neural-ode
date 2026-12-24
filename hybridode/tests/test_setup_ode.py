"""The integrator: against analytic solutions, with gradients, compiled and batched."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybridode.setup.blocks.ode import count_evaluations, integrate, solver_steps, use_solver


def decay(t: jax.Array, y: jax.Array, k: jax.Array) -> jax.Array:  # noqa: ARG001
    """`dy/dt = -k y`, solved by `y0 exp(-k t)`."""
    return -k * y


TS = jnp.linspace(0.0, 2.0, 9)


def test_exponential_decay() -> None:
    y0 = jnp.asarray([1.0, 3.0])
    ys = integrate(decay, y0, TS, args=jnp.asarray(1.5), rtol=1e-8, atol=1e-10)
    assert ys.shape == (9, 2)
    np.testing.assert_allclose(ys, y0 * np.exp(-1.5 * np.asarray(TS))[:, None], rtol=1e-6)


def test_start_is_the_first_time() -> None:
    """The solution starts at `ts[0]`, which need not be zero, and equals `y0` there."""
    ts = jnp.asarray([1.0, 1.5, 3.0])
    ys = integrate(decay, jnp.asarray([2.0]), ts, args=jnp.asarray(0.5), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(ys[:, 0], 2.0 * np.exp(-0.5 * (np.asarray(ts) - 1.0)), rtol=1e-6)


def test_gradient_equals_the_analytic_derivative() -> None:
    """`d y(T) / d k = -T y0 exp(-k T)` and `d y(T) / d y0 = exp(-k T)`."""

    def last(k: jax.Array, y0: jax.Array) -> jax.Array:
        return integrate(decay, y0, TS, args=k, rtol=1e-8, atol=1e-10)[-1, 0]

    k, y0 = jnp.asarray(1.5), jnp.asarray([2.0])
    d_k, d_y0 = jax.grad(last, argnums=(0, 1))(k, y0)
    np.testing.assert_allclose(d_k, -2.0 * 2.0 * np.exp(-3.0), rtol=1e-5)
    np.testing.assert_allclose(d_y0, [np.exp(-3.0)], rtol=1e-5)


def test_compiled_and_batched() -> None:
    """One compiled function solves many problems with their own rates and initial values."""
    batch = jax.jit(jax.vmap(lambda y0, k: integrate(decay, y0, TS, args=k), in_axes=(0, 0)))
    y0, k = jnp.asarray([[1.0], [2.0], [4.0]]), jnp.asarray([0.5, 1.0, 2.0])
    ys = batch(y0, k)
    assert ys.shape == (3, 9, 1)
    expected = np.asarray(y0)[:, None, :] * np.exp(
        -np.asarray(k)[:, None, None] * np.asarray(TS)[None, :, None]
    )
    np.testing.assert_allclose(ys, expected, rtol=1e-3, atol=1e-5)


def test_too_many_steps_is_an_error() -> None:
    """A problem which needs more steps than allowed fails instead of returning a wrong curve."""
    with pytest.raises(Exception, match="max_steps"):
        integrate(decay, jnp.asarray([1.0]), TS, args=jnp.asarray(1.0), max_steps=1)


def test_solver_steps() -> None:
    """A stricter tolerance takes more steps; at the limit the count is the limit, `integrate` raises."""
    y0, k = jnp.ones(1), jnp.asarray(5.0)
    loose = solver_steps(decay, y0, TS, k, rtol=1e-3, atol=1e-5)
    strict = solver_steps(decay, y0, TS, k, rtol=1e-8, atol=1e-10)
    assert 0 < int(loose) < int(strict)
    assert int(solver_steps(decay, y0, TS, k, max_steps=3)) == 3
    with pytest.raises(RuntimeError, match="maximum number of solver steps"):
        integrate(decay, y0, TS, k, max_steps=3)


def test_count_evaluations() -> None:
    """The evaluations of the right-hand side are counted while the compiled solve runs."""
    y0, k = jnp.ones(1), jnp.asarray(5.0)
    steps = int(solver_steps(decay, y0, TS, k))
    with count_evaluations() as forward:
        jax.block_until_ready(jax.jit(lambda k: integrate(decay, y0, TS, k))(k))
    # Tsit5 evaluates the right-hand side six times per step (the first stage of a step is the last of the one
    # before) and a few times to choose the first step
    assert 5 * steps <= forward.calls <= 7 * steps + 3
    # the gradient runs the forward pass and then recomputes and differentiates the steps
    with count_evaluations() as gradient:
        jax.block_until_ready(jax.jit(jax.grad(lambda k: integrate(decay, y0, TS, k).sum()))(k))
    assert gradient.calls > 2 * forward.calls
    # a stricter tolerance costs more evaluations, and nothing is counted outside the block
    with count_evaluations() as strict:
        jax.block_until_ready(jax.jit(lambda k: integrate(decay, y0, TS, k, rtol=1e-8, atol=1e-10))(k))
    assert strict.calls > forward.calls
    before = strict.calls
    jax.block_until_ready(jax.jit(lambda k: integrate(decay, y0, TS, k, rtol=1e-5))(k))
    assert strict.calls == before


def test_use_solver() -> None:
    """Another solver of the same order gives the same solution up to the tolerance, and is put back."""
    y0, k = jnp.ones(1), jnp.asarray(2.0)
    reference = np.exp(-2.0 * np.asarray(TS))
    default = np.asarray(integrate(decay, y0, TS, k, rtol=1e-8, atol=1e-10))[:, 0]
    with use_solver("dopri5"):
        other = np.asarray(integrate(decay, y0, TS, k, rtol=1e-8, atol=1e-10))[:, 0]
    np.testing.assert_allclose(other, reference, rtol=1e-6)
    assert not np.array_equal(default, other)
    # after the block the default solver is used again
    np.testing.assert_array_equal(
        np.asarray(integrate(decay, y0, TS, k, rtol=1e-8, atol=1e-10))[:, 0], default
    )
    with pytest.raises(ValueError, match="solver must be one of"):
        with use_solver("euler"):
            pass
