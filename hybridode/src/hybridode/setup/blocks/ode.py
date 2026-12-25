"""Solving an ordinary differential equation which a network defines, differentiably.

`integrate` is the one place of the module which knows diffrax: a right-hand side
(a network, or a function of one) goes in, the solution at the requested times
comes out, and `jax.grad` runs through the solver.
"""

import contextlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import diffrax
import jax

#: right-hand side `field(t, y, args) -> dy/dt`, with `y` and the result of the same shape
Field = Callable[[jax.Array, jax.Array, Any], jax.Array]

#: the solvers which a model can be evaluated with, by name; the first is the one models are trained with
SOLVERS: dict[str, Callable[[], diffrax.AbstractSolver]] = {"tsit5": diffrax.Tsit5, "dopri5": diffrax.Dopri5}

_solver_name = "tsit5"
_counter: "Counter | None" = None


@dataclass
class Counter:
    """The number of evaluations of the right-hand side, counted while it runs."""

    calls: int = 0

    def tick(self) -> None:
        """Counts one evaluation; called from the compiled solver."""
        self.calls += 1


def current_solver() -> str:
    """The name of the solver a trained ODE is solved with right now, as diffrax spells its class.

    The default is the solver models are trained with; inside `use_solver` it is that solver. Reports
    and figures read the name here instead of repeating it.
    """
    return SOLVERS[_solver_name].__name__


@contextlib.contextmanager
def use_solver(name: str) -> Iterator[None]:
    """Solves with the solver `name` of `SOLVERS` inside the block, for the evaluation of a trained model.

    The solver is chosen when a function is traced, so it has to be traced inside the block: a function
    which was compiled before keeps the solver it was compiled with.

    Raises:
        ValueError: `name` is not a solver of `SOLVERS`.
    """
    global _solver_name
    if name not in SOLVERS:
        raise ValueError(f"the solver must be one of {sorted(SOLVERS)}, not {name!r}")
    previous, _solver_name = _solver_name, name
    try:
        yield
    finally:
        _solver_name = previous


@contextlib.contextmanager
def count_evaluations() -> Iterator[Counter]:
    """Counts the evaluations of the right-hand side of the solves which are traced inside the block.

    The count is made while the compiled function runs, by a callback in the right-hand side, so it is
    exact and includes the evaluations the solver repeats for a rejected step and the ones which
    the backward pass recomputes. A function has to be traced inside the block, and run one patient at a
    time: under `jax.vmap` every patient takes the steps of the slowest one.
    """
    global _counter
    previous, _counter = _counter, Counter()
    try:
        yield _counter
    finally:
        _counter = previous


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
    if _counter is not None:
        field = _counted(field, _counter)
    return diffrax.diffeqsolve(
        diffrax.ODETerm(field),
        SOLVERS[_solver_name](),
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


def _counted(field: Field, counter: Counter) -> Field:
    """The right-hand side which counts its own evaluations."""

    def counting(t: jax.Array, y: jax.Array, args: Any) -> jax.Array:
        jax.debug.callback(counter.tick)
        return field(t, y, args)

    return counting
