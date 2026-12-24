# Simulation

[`JaxModel`](../api/model.md#sbml2jax.model.JaxModel) is the generated module as a differentiable object. It is an [equinox](https://github.com/patrick-kidger/equinox) module with two fields:

- `p`: the inputs, a float64 array with the values of `INPUTS`. It is the only array of the model, so `jax.grad` of a function of the model gives the gradient with respect to every input.
- `module`: the generated module, a static field.

```python
from pathlib import Path

from sbml2jax.model import JaxModel, Segment, SolverSettings
from sbml2jax.pinned import fetch, read_pinned

# the apixaban model at its pinned commit, see "Pinned models"
sbml_path = fetch(read_pinned(Path("examples/models/models.toml"))["apixaban"])
model = JaxModel.from_sbml(sbml_path)
```

## Simulating

`simulate(ts, segments=None, settings=None)` returns the outputs at the times `ts`, an array of shape `(len(ts), len(OUTPUTS))`. The simulation starts at `ts[0]` with the states and constants of `initial(p, ts[0])`; the output times must not decrease.

```python
import jax.numpy as jnp

ts = jnp.linspace(0.0, 24 * 60.0, 241)
ys = model.simulate(ts)
cve = ys[:, model.module.OUTPUTS.index("Cve_api")]
```

`simulate_states(ts, segments=None, settings=None)` takes the same arguments and returns the ODE state vector and the constants at the times `ts`, arrays of shape `(len(ts), len(STATES))` and `(len(ts), len(CONSTANTS))`. A species is a state as its amount `<id>_amount`, not as its concentration. `simulate` is `jax.vmap(module.outputs)(ts, *simulate_states(ts, ...))`; the constants are returned because segments and events may change them.

## Segments

A timecourse is a sequence of [`Segment`](../api/model.md#sbml2jax.model.Segment)s. A segment runs from the end of the previous one (or from `ts[0]`) to its `end`; its `changes` set states or constants to new values at its start, and the integration restarts from there. This is how doses are given, as in roadrunner and sbmlsim timecourses, without SBML events:

```python
bid = [
    Segment(end=12 * 60.0, changes={"PODOSE_api": 5.0}),
    Segment(end=24 * 60.0, changes={"PODOSE_api": 5.0}),
]
ys = model.simulate(ts, bid)
```

- A change of a state sets it, for example the amount in the oral dosing compartment. A change of a constant sets a parameter from that time on. Any other name raises `KeyError`.
- Initial assignments are not evaluated again after a change, which matches roadrunner when a value is set during a timecourse.
- An output time equal to the end of a segment belongs to the next segment, so it shows the value after the change; the last segment includes its end.
- Without segments there is one segment from `ts[0]` to `ts[-1]` without changes.
- The ends and the values of the changes may be traced (`jax.jit`, `jax.vmap`), only the number of segments is fixed.

## Events

The events of a model are executed during the simulation, with their trigger, delay, priority, `persistent`, `initialValue` and `useValuesFromTriggerTime`, as SBML Level 3 defines them:

1. The integration stops where a trigger changes, a root of a continuous function of the trigger which diffrax locates in the step (for `a > b` the function `a - b`, for `x && y` the minimum of the functions of `x` and `y`), and at the execution of a delayed event.
2. A trigger which turned true schedules its event at the time plus its delay, with the values of its assignments from that time if it uses the values from the trigger time. A trigger which turned false drops the executions of its event unless it is persistent.
3. The executions due are executed one by one, the highest priority first (no priority is 0), ties in the order of the model. After each execution the triggers are evaluated again, so an event can trigger or drop another one.
4. The integration restarts with the states and constants after the events. An output time at an event shows the values after it.

The event engine runs inside JAX, in the loops of `equinox.internal` on which diffrax builds its adjoints. So `jax.jit`, `jax.vmap` and `jax.grad` work with events, and the derivative includes the shift of an event time with the inputs, e.g. of a dose at the time `t_dose` with respect to `t_dose`. Events and [segments](#segments) can be combined; a change of a segment can turn a trigger.

A trigger is found at the end of a step of the solver, which is at most `max_step` long: a trigger which holds for a shorter time than a step can be stepped over. A smaller `max_step` finds it. Triggers without a continuous function, an equality `time == 1` or a boolean variable, are not supported.

## Inputs

`with_inputs` returns a copy with other input values; the model itself is immutable:

```python
heavy = model.with_inputs({"BW": 100.0})
```

`index(names, of)` gives the positions of names in `"INPUTS"`, `"STATES"` or `"CONSTANTS"`.

## Solver settings

[`SolverSettings`](../api/model.md#sbml2jax.model.SolverSettings) chooses the diffrax solver and its tolerances:

| field | default | content |
| --- | --- | --- |
| `rtol`, `atol` | 1e-8, 1e-10 | tolerances of the `PIDController` |
| `max_steps` | 100000 | maximal number of steps of one integration (between two changes or events) |
| `dt0` | `None` | initial step, chosen by diffrax if `None` |
| `solver` | `"Kvaerno5"` | name of a diffrax solver class; Kvaerno5 is implicit, for stiff PBPK models. An implicit solver solves its nonlinear equations with `Chord`, see below |
| `max_step` | `None` | largest step; `None` is the distance of the output times, `(ts[-1] - ts[0]) / (len(ts) - 1)` |
| `adjoint` | `"RecursiveCheckpointAdjoint"` | name of a diffrax adjoint class: how the simulation is differentiated, see [Gradients](#gradients) |
| `max_segments` | 100000 | events: maximal number of integrations between the changes of the triggers |
| `max_pending` | `None` | events: maximal number of scheduled executions at a time; `None` is 100, at least twice the number of events |

Without events, the steps end at the output times (`step_ts`), so the values there are those of the solver and not of its interpolation. With events they are interpolated in the steps, since `step_ts` differentiates the start of an integration, an event time, wrongly (diffrax 0.7.2).

`Chord` is the chord method of diffrax (`VeryChord`) which also ends at an increment below 1 % of the tolerances. `VeryChord` takes a ratio of two increments above 2 for a divergence; for a stage whose prediction is exact, e.g. of a rate which is almost constant, both increments are rounding errors, their ratio is random, and every step is rejected.

```python
ys = model.simulate(ts, bid, SolverSettings(rtol=1e-10, atol=1e-12))
```

The verification against roadrunner uses `rtol=1e-10`, `atol=1e-12`.

## Gradients

```python
import jax

def loss(model: JaxModel) -> jax.Array:
    return jnp.mean(model.simulate(ts, bid)[:, model.module.OUTPUTS.index("Cve_api")])

grad = jax.grad(loss)(model)  # a JaxModel, grad.p holds d loss / d p
```

diffrax differentiates through the solve; the gradient also passes through the initial assignments of the model, which `initial` evaluates from `p`, and through the times of events.

`SolverSettings(adjoint=...)` chooses how: `"RecursiveCheckpointAdjoint"` (the default) for reverse mode, `jax.grad`; `"ForwardMode"` for forward mode, `jax.jacfwd` and `jax.jvp`, which is faster for a Jacobian with respect to few inputs; `"DirectAdjoint"` for both, at a longer compilation.

```python
forward = SolverSettings(adjoint="ForwardMode")
jacobian = jax.jacfwd(lambda p: JaxModel(p=p, module=model.module).simulate(ts, bid, forward))(model.p)
```

## Compilation and batching

Only the number of output times and of segments fixes the structure of the solve. Everything else may be traced: the inputs `p`, the output times `ts`, the ends of the segments and the values of their changes, for example the dose. So `simulate` is compiled with `jax.jit` and batched over subjects, doses and sampling times with `jax.vmap`:

```python
import numpy as np

ts = np.linspace(0, 24 * 60, 49)
k = model.module.INPUTS.index("BW")

def subject(weight: jax.Array, dose: jax.Array) -> jax.Array:
    m = JaxModel(p=model.p.at[k].set(weight), module=model.module)
    return m.simulate(ts, [Segment(end=24 * 60.0, changes={"PODOSE_api": dose})])

batch = jax.jit(jax.vmap(subject))
ys = batch(jnp.asarray([55.0, 75.0, 100.0]), jnp.asarray([2.5, 10.0, 25.0]))  # (3, 49, outputs)
```

The function is compiled once; further calls with other values reuse it, also with other output times of the same number, so patients with their own sampling times can be batched: `jax.vmap(lambda ts: model.simulate(ts))(sampling_times)`. `tests/test_jit.py` checks that jitted, batched and eager simulations and their gradients agree, `tests/test_events.py` the same with events.

## The right-hand side

`JaxModel.rhs(t, y, c)` returns `module.rhs(t, y, c)`, and `simulate` integrates `self.rhs`. A subclass which overrides it, with neural networks as additional fields, is a hybrid model; see [Models](../models/index.md).
