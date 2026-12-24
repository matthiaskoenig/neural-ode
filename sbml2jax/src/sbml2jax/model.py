"""The generated model as a differentiable object and its simulation.

`JaxModel` is an equinox module: the inputs `p` are its only array field, so
`jax.grad` of a loss of `model.simulate(...)` gives the gradient with respect
to every input. The functions of the generated module are static. Hybrid
models (work package 2) subclass `JaxModel` and add networks as fields.

`simulate` solves the ODE system with diffrax. Dosing and other changes are
`Segment`s: the integration restarts at the start of each segment with the
changes applied to states or constants, as roadrunner/sbmlsim timecourses do.

The output times, the inputs `p`, the values of the changes and the ends of
the segments may be traced; only the number of output times and of segments
fixes the structure of the solve. So `simulate` can be compiled with
`jax.jit` and batched with `jax.vmap` over inputs, doses and output times.

The events of a model are executed by an event engine inside JAX: the
integration stops where a trigger changes (a root of its function, found by
diffrax) and at the execution of a delayed event, executes the events due by
their priority, and restarts. The loops are those of `equinox.internal`, on
which diffrax builds its adjoints, so `jax.jit`, `jax.vmap` and `jax.grad`
work with events, and the derivative includes the shift of an event time with
the inputs.
"""

import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

import diffrax
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import optimistix as optx

from sbml2jax.convert import convert_sbml2jax, load_module

#: the most executions of events at one time; more is an infinite cascade
MAX_CASCADE = 10_000
#: the root of a trigger is located to ROOT_TOLERANCE; its change is searched
#: within ROOT_WINDOW of the root (relative to the time)
ROOT_TOLERANCE = 1e-12
ROOT_WINDOW = 1e-10


@dataclass(frozen=True)
class SolverSettings:
    """Settings of the diffrax solve."""

    rtol: float = 1e-8
    atol: float = 1e-10
    max_steps: int = 100_000
    """the most steps of one integration (between two changes or events)"""
    dt0: float | None = None
    solver: str = "Kvaerno5"
    """a diffrax solver class name; Kvaerno5 is implicit (stiff PBPK models).
    An implicit solver solves its nonlinear equations with `Chord`."""
    max_step: float | None = None
    """the largest step; by default the distance of the output times,
    `(ts[-1] - ts[0]) / (len(ts) - 1)`, so that no trigger is stepped over"""
    adjoint: str = "RecursiveCheckpointAdjoint"
    """a diffrax adjoint class name: `RecursiveCheckpointAdjoint` for reverse
    mode (`jax.grad`), `ForwardMode` for forward mode (`jax.jacfwd`),
    `DirectAdjoint` for both"""
    max_segments: int = 100_000
    """events: the most integrations between the changes of the triggers"""
    max_pending: int | None = None
    """events: the most scheduled executions at a time, by default 100 and at
    least twice the number of events"""


@dataclass(frozen=True)
class Segment:
    """Part of a timecourse, from the end of the previous segment to `end`."""

    end: float | jax.Array
    changes: Mapping[str, float | jax.Array] = field(default_factory=dict)
    """state or constant name -> value set at the start of the segment"""


class Chord(diffrax.VeryChord):
    """The chord method of an implicit solver, converged below `kappa`.

    The iteration of a stage whose prediction is exact, e.g. of a rate which is
    almost constant, is at the rounding errors from its first step on, and the
    ratio of two of them is random: `diffrax.VeryChord` takes a ratio above 2
    for a divergence and rejects the step, under `jax.jit` every step. An
    increment below `kappa` of the tolerances has converged, whatever the ratio
    (https://github.com/patrick-kidger/diffrax/issues/782).
    """

    def terminate(self, fn, y, args, options, state, tags):  # noqa: D102
        terminate, result = super().terminate(fn, y, args, options, state, tags)
        successful = optx.RESULTS.successful
        small = (state.diffsize < self.kappa) & (state.result == successful)
        return terminate | small, optx.RESULTS.where(small, successful, result)


class ChangeBisection(optx.AbstractRootFinder):
    """The root finder of a change of the triggers in a step of the integration.

    diffrax passes the step as `lower` and `upper`, in which `_trigger_change`
    turns from at most 0 to positive. A bisection always converges, Newton's
    method can leave the step (e.g. a trigger `sin(10 * time) < 0`). The root
    is the first time of the final interval at which the function is positive.
    """

    rtol: float
    atol: float
    norm: ClassVar = jnp.abs

    def init(self, fn, y, args, options, f_struct, aux_struct, tags):  # noqa: D102, ARG002
        lower = jnp.asarray(options["lower"], f_struct.dtype)
        upper = jnp.asarray(options["upper"], f_struct.dtype)
        lower_value, _ = fn(lower, args)
        upper_value, _ = fn(upper, args)
        lower = jnp.where(upper_value == 0.0, upper, lower)
        return lower, upper, lower_value <= upper_value

    def step(self, fn, y, args, options, state, tags):  # noqa: D102, ARG002
        lower, upper, increasing = state
        middle = lower + (upper - lower) / 2
        value, aux = fn(middle, args)
        before = (value <= 0.0) == increasing
        lower = jnp.where(before, middle, lower)
        upper = jnp.where(before, upper, middle)
        return upper, (lower, upper, increasing), aux

    def terminate(self, fn, y, args, options, state, tags):  # noqa: D102, ARG002
        lower, upper, _ = state
        small = upper - lower <= self.atol + self.rtol * jnp.abs(upper)
        return small, optx.RESULTS.successful

    def postprocess(self, fn, y, aux, args, options, state, tags, result):  # noqa: D102, ARG002
        return y, aux, {}


class Queue(NamedTuple):
    """The scheduled executions of the events, one per slot of a fixed number."""

    event: jax.Array  # the index of the event, -1 for a free slot
    time: jax.Array  # the time of the execution, inf for a free slot
    values: jax.Array  # the values from the time the trigger turned true
    use_values: jax.Array  # whether the execution assigns `values`
    order: jax.Array  # the number of the scheduling, earlier first at equal priority
    scheduled: jax.Array  # the number of schedulings so far


class _State(NamedTuple):
    """A simulation at the end of an integration, after its events."""

    t: jax.Array
    y: jax.Array
    c: jax.Array
    holds: jax.Array  # whether each trigger holds
    queue: Queue
    ys: jax.Array  # the states at the output times before `filled`
    cs: jax.Array  # the constants at the output times before `filled`
    filled: jax.Array  # the time up to which the output times are filled
    segments: jax.Array  # the number of integrations so far


def _loop_kind(adjoint: diffrax.AbstractAdjoint) -> str:
    """The kind of the loops of the events, which the adjoint differentiates."""
    if isinstance(adjoint, diffrax.ForwardMode):
        return "lax"
    if isinstance(adjoint, diffrax.DirectAdjoint):
        return "bounded"
    return "checkpointed"


def _solver(settings: SolverSettings) -> diffrax.AbstractSolver:
    """The diffrax solver of the settings, an implicit one with `Chord`."""
    cls = getattr(diffrax, settings.solver)
    if issubclass(cls, diffrax.AbstractImplicitSolver):
        return cls(root_finder=diffrax.with_stepsize_controller_tols(Chord)())
    return cls()


class JaxModel(eqx.Module):
    """A generated model with its inputs as trainable array."""

    p: jax.Array
    module: types.ModuleType = eqx.field(static=True)

    @classmethod
    def from_sbml(cls, sbml_path: Path, module_path: Path | None = None) -> "JaxModel":
        """Convert `sbml_path` and return the model with the SBML input values."""
        source = convert_sbml2jax(sbml_path, module_path)
        name = f"sbml2jax_{sbml_path.stem.replace('-', '_').replace('.', '_')}"
        if module_path is not None:
            module = load_module(path=module_path, name=name)
        else:
            module = load_module(source=source, name=name)
        return cls.from_module(module)

    @classmethod
    def from_module(cls, module: types.ModuleType) -> "JaxModel":
        """Return the model of a generated module with its input values."""
        return cls(p=jnp.asarray(module.INPUT_VALUES, dtype=jnp.float64), module=module)

    def index(self, names: Sequence[str], of: str) -> jax.Array:
        """Return the indices of `names` in `INPUTS`, `STATES` or `CONSTANTS`."""
        vector: tuple[str, ...] = getattr(self.module, of)
        return jnp.asarray([vector.index(n) for n in names], dtype=int)

    def with_inputs(self, values: Mapping[str, float]) -> "JaxModel":
        """Return a copy with the inputs `values` changed."""
        p = self.p
        for name, value in values.items():
            p = p.at[self.module.INPUTS.index(name)].set(value)
        return eqx.tree_at(lambda m: m.p, self, p)

    def rhs(self, t: jax.Array, y: jax.Array, c: jax.Array) -> jax.Array:
        """Return the derivatives; subclasses add network terms here."""
        return self.module.rhs(t, y, c)

    def simulate(
        self,
        ts: jax.Array,
        segments: Sequence[Segment] | None = None,
        settings: SolverSettings | None = None,
    ) -> jax.Array:
        """Simulate and return the outputs at the times `ts`.

        Args:
            ts: output times which do not decrease; the simulation starts at
                `ts[0]`. They may be traced (`jax.jit`, `jax.vmap`).
            segments: changes during the timecourse; default one segment to
                `ts[-1]` without changes. The ends and the values of the
                changes may be traced, their number not.
            settings: solver settings, `SolverSettings()` by default.

        Returns:
            Array of shape `(len(ts), len(OUTPUTS))`. An output time at the
            end of a segment or at an event has the values after it.

        Raises:
            KeyError: a change names neither a state nor a constant.
            equinox.EquinoxRuntimeError: as `simulate_states`.
        """
        ts = jnp.asarray(ts, dtype=jnp.float64)
        ys, cs = self.simulate_states(ts, segments, settings)
        return jax.vmap(self.module.outputs)(ts, ys, cs)

    def simulate_states(
        self,
        ts: jax.Array,
        segments: Sequence[Segment] | None = None,
        settings: SolverSettings | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Simulate and return the states and the constants at the times `ts`.

        The states are the ODE state vector u(t) in the order of `STATES`, for
        a species the amount `<id>_amount` and not its concentration. The
        constants are returned as well because segments and events may change
        them: `module.outputs(t, y, c)` of a row of both gives the outputs of
        `simulate`.

        Args:
            ts: output times which do not decrease; the simulation starts at
                `ts[0]`. They may be traced (`jax.jit`, `jax.vmap`).
            segments: changes during the timecourse; default one segment to
                `ts[-1]` without changes. The ends and the values of the
                changes may be traced, their number not.
            settings: solver settings, `SolverSettings()` by default.

        Returns:
            Arrays of shape `(len(ts), len(STATES))` and
            `(len(ts), len(CONSTANTS))`. An output time at the end of a
            segment or at an event has the values after it.

        Raises:
            KeyError: a change names neither a state nor a constant.
            equinox.EquinoxRuntimeError: decreasing output times or segment
                ends, a failed integration or more than `max_steps` steps, an
                infinite cascade of events, more than `max_segments`
                integrations or `max_pending` scheduled executions.
        """
        settings = settings or SolverSettings()
        module = self.module
        ts = jnp.asarray(ts, dtype=jnp.float64)
        ts = eqx.error_if(ts, jnp.any(ts[1:] < ts[:-1]), "The output times ts must not decrease.")
        points = ts.shape[0]
        t0 = ts[0]
        segments = list(segments) if segments else [Segment(end=ts[-1])]
        for segment in segments:
            for name in segment.changes:
                if name not in module.STATES and name not in module.CONSTANTS:
                    raise KeyError(f"'{name}' is neither a state nor a constant")

        max_step = settings.max_step
        if max_step is None:
            spacing = (ts[-1] - t0) / (points - 1) if points > 1 else jnp.inf
            max_step = jnp.where(spacing > 0.0, spacing, jnp.inf)
        solver = _solver(settings)
        adjoint = getattr(diffrax, settings.adjoint)()
        y, c = module.initial(self.p, t0)
        ys = jnp.zeros((points, y.shape[0]))
        cs = jnp.zeros((points, c.shape[0]))

        if module.EVENTS:
            ys, cs = self._simulate_events(ts, segments, settings, solver, adjoint, max_step, y, c, ys, cs)
        else:
            ys, cs = self._simulate_segments(ts, segments, settings, solver, adjoint, max_step, y, c, ys, cs)
        return ys, cs

    # without events ----------------------------------------------------------

    def _simulate_segments(self, ts, segments, settings, solver, adjoint, max_step, y, c, ys, cs):
        """Integrate segment by segment; the steps end at the output times."""
        states, constants = self.module.STATES, self.module.CONSTANTS
        term = diffrax.ODETerm(lambda t, y, c: self.rhs(t, y, c))
        start = ts[0]
        for k, segment in enumerate(segments):
            y, c = _apply(segment.changes, y, c, states, constants)
            end = eqx.error_if(
                jnp.asarray(segment.end, dtype=jnp.float64),
                segment.end < start,
                "The ends of the segments must not decrease.",
            )
            last = k == len(segments) - 1
            # the output times of this segment; the end of a segment belongs to the next
            inside = (ts >= start) & ((ts <= end) if last else (ts < end))
            save = jnp.clip(ts, start, end)
            solution = diffrax.diffeqsolve(
                term,
                solver,
                t0=start,
                t1=end,
                dt0=settings.dt0,
                y0=y,
                args=c,
                saveat=diffrax.SaveAt(subs=[diffrax.SubSaveAt(ts=save), diffrax.SubSaveAt(t1=True)]),
                # the steps end at the output times, whose values are those of the
                # solver, not of its interpolation of a lower order
                stepsize_controller=diffrax.PIDController(
                    rtol=settings.rtol, atol=settings.atol, dtmax=max_step, step_ts=save
                ),
                adjoint=adjoint,
                max_steps=settings.max_steps,
            )
            points, final = solution.ys
            ys = jnp.where(inside[:, None], points, ys)
            cs = jnp.where(inside[:, None], c, cs)
            y = final[0]
            start = end
        return ys, cs

    # with events -------------------------------------------------------------

    def _simulate_events(self, ts, segments, settings, solver, adjoint, max_step, y, c, ys, cs):
        """Integrate with the event engine, segment by segment."""
        module = self.module
        states, constants = module.STATES, module.CONSTANTS
        kind = _loop_kind(adjoint)
        max_pending = settings.max_pending or max(100, 2 * len(module.EVENTS))
        queue = Queue(
            event=jnp.full(max_pending, -1),
            time=jnp.full(max_pending, jnp.inf),
            values=jnp.zeros((max_pending, module.EVENT_WIDTH)),
            use_values=jnp.zeros(max_pending, dtype=bool),
            order=jnp.zeros(max_pending, dtype=int),
            scheduled=jnp.asarray(0),
        )
        start = ts[0]
        # the triggers before the start have their initial values
        holds = jnp.asarray(module.EVENT_INITIAL_VALUES)
        y, c, holds, queue = self._execute_events(start, y, c, holds, queue, kind)
        # the values at the output times are interpolated in the steps; `step_ts`
        # differentiates the start of an integration, an event time, wrongly
        # (diffrax 0.7.2, https://github.com/patrick-kidger/diffrax/issues/772)
        controller = diffrax.PIDController(rtol=settings.rtol, atol=settings.atol, dtmax=max_step)
        event = diffrax.Event(
            self._trigger_change, ChangeBisection(rtol=ROOT_TOLERANCE, atol=ROOT_TOLERANCE), direction=True
        )

        for k, segment in enumerate(segments):
            if segment.changes:
                y, c = _apply(segment.changes, y, c, states, constants)
                # a change can turn a trigger
                y, c, holds, queue = self._execute_events(start, y, c, holds, queue, kind)
            end = eqx.error_if(
                jnp.asarray(segment.end, dtype=jnp.float64),
                segment.end < start,
                "The ends of the segments must not decrease.",
            )
            last = k == len(segments) - 1

            def integrate(state: _State, end: jax.Array = end, last: bool = last) -> _State:
                return self._integrate(
                    state, ts, end, last, settings, solver, controller, adjoint, event, kind
                )

            state = eqxi.while_loop(
                lambda state, end=end: state.t < end,
                integrate,
                _State(start, y, c, holds, queue, ys, cs, start, jnp.asarray(0)),
                max_steps=settings.max_segments,
                kind=kind,
            )
            state = eqx.error_if(
                state, state.t < end, f"The integration took more than {settings.max_segments} integrations."
            )
            y, c, holds, queue, ys, cs = state.y, state.c, state.holds, state.queue, state.ys, state.cs
            if last:
                # the output times at the end, after its events
                after = ts >= state.filled
                ys = jnp.where(after[:, None], y, ys)
                cs = jnp.where(after[:, None], c, cs)
            start = end
        return ys, cs

    def _integrate(self, state, ts, end, last, settings, solver, controller, adjoint, event, kind) -> _State:
        """Integrate to a change of a trigger, a delayed execution or the end; execute the events."""
        t_stop = jnp.minimum(end, jnp.min(state.queue.time))
        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(lambda t, y, args: self.rhs(t, y, args[0])),
            solver,
            t0=state.t,
            t1=t_stop,
            dt0=settings.dt0,
            y0=state.y,
            args=(state.c, state.holds),
            saveat=diffrax.SaveAt(
                subs=[diffrax.SubSaveAt(ts=jnp.clip(ts, state.t, t_stop)), diffrax.SubSaveAt(t1=True)]
            ),
            stepsize_controller=controller,
            adjoint=adjoint,
            event=event,
            max_steps=settings.max_steps,
        )
        assert solution.ts is not None and solution.ys is not None
        t_root = solution.ts[1][0]
        y_root = solution.ys[1][0]
        at_root = solution.event_mask
        t_change, changed = self._first_change(t_root, y_root, state.c, state.holds, state.t)
        # the time of the change differs from the root by the rounding, which
        # carries no derivative; the derivative of the root comes from the root finder
        t_change = jnp.where(at_root & changed, t_change, t_root)
        t_next = jax.lax.stop_gradient(t_change) + (t_root - jax.lax.stop_gradient(t_root))
        offset = jax.lax.stop_gradient(t_change - t_root)
        y_next = y_root + offset * self.rhs(t_root, y_root, state.c)
        # the output times before the end of this integration; at a delayed
        # execution and at the end of a segment to the rounding of the time
        t_points = jnp.where(at_root, t_next, t_next - 1e-14 * jnp.maximum(1.0, jnp.abs(t_next)))
        if not last:
            # the end of a segment belongs to the next segment
            t_points = jnp.where(t_next >= end, jnp.minimum(t_points, end), t_points)
        inside = (ts >= state.filled) & (ts < t_points)
        y_points = jnp.where((ts <= t_root)[:, None], solution.ys[0], y_next)
        ys = jnp.where(inside[:, None], y_points, state.ys)
        cs = jnp.where(inside[:, None], state.c, state.cs)
        y, c, holds, queue = self._execute_events(t_next, y_next, state.c, state.holds, state.queue, kind)
        filled = jnp.maximum(state.filled, t_points)
        return _State(t_next, y, c, holds, queue, ys, cs, filled, state.segments + 1)

    def _trigger_change(self, t: jax.Array, y: jax.Array, args: tuple, **kwargs: Any) -> jax.Array:  # noqa: ARG002
        """The root function of a change of the triggers, positive where one changed."""
        c, holds = args
        roots = self.module.event_triggers(t, y, c)
        return jnp.max(jnp.where(holds, -roots, roots))

    def _first_change(self, t, y, c, holds, t_start) -> tuple[jax.Array, jax.Array]:
        """The time at which a trigger changes, near the root of its function at `t`.

        The root is located to `ROOT_TOLERANCE`; the trigger changes at its root
        or right after it. A bisection on the linear extrapolation of the states
        finds the first time with a change within `ROOT_WINDOW` of `t`: `time >= 1`
        changes at 1, `time > 1` just after 1, so that a delay added to it stays
        after the root.

        Returns:
            The time of the change, and whether a trigger changes near `t` at all.
        """
        conditions = self.module.event_conditions
        dy = self.rhs(t, y, c)

        def changed(t_point: jax.Array) -> jax.Array:
            return jnp.any(conditions(t_point, y + (t_point - t) * dy, c) != holds)

        def bisect(_: int, bounds: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            t_low, t_high = bounds
            t_middle = t_low + (t_high - t_low) / 2
            change = changed(t_middle)
            return jnp.where(change, t_low, t_middle), jnp.where(change, t_middle, t_high)

        window = ROOT_WINDOW * jnp.maximum(1.0, jnp.abs(t))
        t_first = jnp.maximum(t - window, t_start)
        early = changed(t_first)
        late = changed(t + window)
        t_low, t_high = jax.lax.fori_loop(0, 64, bisect, (t_first, t + window))
        turned = conditions(t_high, y + (t_high - t) * dy, c) != holds
        roots = self.module.event_triggers(t_low, y + (t_low - t) * dy, c)
        at_root = jnp.any(turned & (roots == 0.0))
        t_after = t_low + 1e-13 * jnp.maximum(1.0, jnp.abs(t_low))
        t_high = jnp.where(at_root, t_after, t_high)
        t_change = jnp.where(early, t_first, jnp.where(late, t_high, t))
        return t_change, early | late

    def _execute_events(self, t, y, c, holds, queue, kind) -> tuple[jax.Array, jax.Array, jax.Array, Queue]:
        """Execute the events due at the time `t`.

        1. A trigger which turned true schedules an execution of its event at t
           plus its delay, with the values of its assignments if it uses the
           values from the trigger time; a trigger which turned false drops the
           executions of its event unless it is persistent.
        2. Of the executions due, the one of the highest priority is executed
           (no priority is 0), ties in the order of `EVENTS`, then of their
           scheduling, which SBML leaves to chance.
        3. The triggers are evaluated with the new states and constants, from
           step 1 until no execution is due. More than `MAX_CASCADE` executions
           at one time raise.
        """
        module = self.module
        n_events = len(module.EVENTS)
        persistent = jnp.asarray(module.EVENT_PERSISTENT)
        use_trigger_values = jnp.asarray(module.EVENT_USE_TRIGGER_VALUES)
        slots = jnp.arange(queue.event.shape[0])

        def put(event_index: jax.Array, y: jax.Array, c: jax.Array, queue: Queue) -> Queue:
            free = eqx.error_if(
                queue.event < 0,
                ~jnp.any(queue.event < 0),
                "More executions of events are scheduled than `max_pending`.",
            )
            here = slots == jnp.argmax(free)
            values = module.event_values(event_index, t, y, c)
            return Queue(
                event=jnp.where(here, event_index, queue.event),
                time=jnp.where(here, t + module.event_delay(event_index, t, y, c), queue.time),
                values=jnp.where(here[:, None], values[None, :], queue.values),
                use_values=jnp.where(here, use_trigger_values[event_index], queue.use_values),
                order=jnp.where(here, queue.scheduled, queue.order),
                scheduled=queue.scheduled + 1,
            )

        def schedule(event_index: jax.Array, carry: tuple) -> tuple:
            y, c, queue, turned = carry
            queue = jax.lax.cond(turned[event_index], put, _unchanged, event_index, y, c, queue)
            return y, c, queue, turned

        def cascade(carry: tuple) -> tuple:
            y, c, holds, queue, executions, _ = carry
            holds_now = module.event_conditions(t, y, c)
            dropped = holds & ~holds_now & ~persistent
            drop = (queue.event >= 0) & dropped[jnp.maximum(queue.event, 0)]
            queue = _free(queue, drop)
            turned = holds_now & ~holds
            y, c, queue, _ = jax.lax.fori_loop(0, n_events, schedule, (y, c, queue, turned))
            holds = holds_now

            due = (queue.event >= 0) & (queue.time <= t)
            event = jnp.maximum(queue.event, 0)
            priority = jnp.where(due, module.event_priorities(t, y, c)[event], -jnp.inf)
            first = due & (priority == jnp.max(priority))
            first &= queue.event == jnp.min(jnp.where(first, queue.event, n_events))
            first &= queue.order == jnp.min(jnp.where(first, queue.order, queue.scheduled))
            slot = jnp.argmax(first)
            executed = jnp.any(due)
            event_index = event[slot]
            values = jnp.where(
                queue.use_values[slot], queue.values[slot], module.event_values(event_index, t, y, c)
            )
            y_new, c_new = module.event_assign(event_index, t, y, c, values)
            y = jnp.where(executed, y_new, y)
            c = jnp.where(executed, c_new, c)
            done = executed & (slots == slot)
            queue = _free(queue, done)
            executions = executions + executed
            holds = eqx.error_if(
                holds,
                executions > MAX_CASCADE,
                f"More than {MAX_CASCADE} events were executed at one time, an infinite cascade.",
            )
            return y, c, holds, queue, executions, executed

        y, c, holds, queue, _, _ = eqxi.while_loop(
            lambda carry: carry[-1],
            cascade,
            (y, c, holds, queue, jnp.asarray(0), jnp.asarray(True)),
            max_steps=MAX_CASCADE + 1,
            kind=kind,
        )
        return y, c, holds, queue


def _unchanged(event_index: jax.Array, y: jax.Array, c: jax.Array, queue: Queue) -> Queue:  # noqa: ARG001
    """The queue of an event whose trigger did not turn true."""
    return queue


def _free(queue: Queue, slots: jax.Array) -> Queue:
    """The queue with the executions in `slots` dropped."""
    return queue._replace(event=jnp.where(slots, -1, queue.event), time=jnp.where(slots, jnp.inf, queue.time))


def _apply(
    changes: Mapping[str, float | jax.Array],
    y: jax.Array,
    c: jax.Array,
    states: tuple[str, ...],
    constants: tuple[str, ...],
) -> tuple[jax.Array, jax.Array]:
    """Set the states and constants of `changes`."""
    for name, value in changes.items():
        if name in states:
            y = y.at[states.index(name)].set(value)
        else:
            c = c.at[constants.index(name)].set(value)
    return y, c
