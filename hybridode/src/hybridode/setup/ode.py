"""Solving an ordinary differential equation which a network defines, differentiably.

`integrate` is the one place of the module which knows diffrax: a right-hand side
(a network, or a function of one) goes in, the solution at the requested times
comes out, and `jax.grad` runs through the solver.
"""

from collections.abc import Callable
from typing import Any

import diffrax
import jax

#: right-hand side `field(t, y, args) -> dy/dt`, with `y` and the result of the same shape
Field = Callable[[jax.Array, jax.Array, Any], jax.Array]


def integrate(
    field: Field,
    y0: jax.Array,
    ts: jax.Array,
    args: Any = None,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_steps: int = 4096,
) -> jax.Array:
    """Solves `dy/dt = field(t, y, args)` from `ts[0]` with `y(ts[0]) = y0`.

    The solver is Tsit5, an explicit Runge-Kutta method for non-stiff problems,
    with adaptive steps. The solution is saved at `ts` and differentiated by
    checkpointed backpropagation through the steps. The function can be traced,
    so it is compiled with `jax.jit` and batched with `jax.vmap`; only the
    number of times is fixed.

    Args:
        field: Right-hand side.
        y0: Initial value, of any shape.
        ts: Increasing times at which the solution is saved, `ts[0]` is the start.
        args: Anything `field` needs besides `t` and `y`, e.g. the inputs of a patient.
        rtol: Relative tolerance of the step size control.
        atol: Absolute tolerance of the step size control.
        max_steps: Largest number of steps; more raises an error.

    Returns:
        The solution `(len(ts), *y0.shape)`.
    """
    return _solve(field, y0, ts, args, rtol, atol, max_steps, throw=True).ys


def solver_steps(
    field: Field,
    y0: jax.Array,
    ts: jax.Array,
    args: Any = None,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_steps: int = 4096,
) -> jax.Array:
    """The number of steps (accepted and rejected) which `integrate` takes for the same problem.

    Where `integrate` raises at `max_steps`, this returns `max_steps`, so the count is the
    cost of the problem and a value at the limit says the limit was hit. It is not differentiated.
    """
    return _solve(field, y0, ts, args, rtol, atol, max_steps, throw=False).stats["num_steps"]


def _solve(
    field: Field,
    y0: jax.Array,
    ts: jax.Array,
    args: Any,
    rtol: float,
    atol: float,
    max_steps: int,
    throw: bool,
) -> diffrax.Solution:
    return diffrax.diffeqsolve(
        diffrax.ODETerm(field),
        diffrax.Tsit5(),
        t0=ts[0],
        t1=ts[-1],
        dt0=None,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=max_steps,
        throw=throw,
    )
