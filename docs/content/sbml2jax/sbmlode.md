# Adopted from sbmlode

[sbmlode](https://github.com/matthiaskoenig/sbmlode) (Matthias König, MIT license) writes the ODE system of an SBML model as code for several languages, among them [diffrax](https://github.com/patrick-kidger/diffrax). Its functions for the conversion to JAX and diffrax which sbml2jax did not have were taken over into sbml2jax: the code is part of sbml2jax, adapted to its architecture, and sbml2jax neither depends on sbmlode nor imports it. This page lists what was taken over, how it differs from sbmlode, and every change of sbml2jax which it required, so that each change can be traced.

The version reviewed is the branch `develop` of sbmlode (0.3.x) with diffrax 0.7.2. Not taken over are the formats of sbmlode which are not JAX: the code for python with scipy, julia and R, the documents in typst, LaTeX and markdown, and the units and names as comments of the code.

## Overview

| function | sbmlode | sbml2jax | tests |
| --- | --- | --- | --- |
| [Events](#events): trigger, delay, priority, `persistent`, `initialValue`, `useValuesFromTriggerTime`, cascades | the event engine of the template `diffrax.py.jinja`, `events.py` | `model.py` (engine), `analysis.py`, `codegen.py`, `jaxmath.trigger_root` | `tests/test_events.py`, SBML test suite |
| [Output times which may be traced](#output-times-which-may-be-traced) | `simulate(ts)` under `equinox.filter_jit` | `JaxModel.simulate`, segment ends traced as well | `tests/test_jit.py` |
| [Choice of the adjoint](#solver) (reverse or forward mode) | `simulate(adjoint=...)` | `SolverSettings.adjoint` | `tests/test_events.py` |
| [`Chord`](#solver), the chord method which ends below the tolerances | `Chord` of the template | `model.Chord`, used by every implicit solver | `tests/test_events.py`, all models |
| [Largest step](#solver), the distance of the output times | `max_step` | `SolverSettings.max_step` | SBML test suite |
| [Steps end at the output times](#solver) (`step_ts`) without events | the template | `JaxModel.simulate` | all models |
| [Rate rule of a stoichiometry](#conversion) | `analysis.py` | `analysis.py` | `tests/test_events.py`, SBML test suite |
| [Defaults of libroadrunner](#conversion): compartment size 1, rate 0 without a kinetic law | `analysis.py` | `analysis.py` | `tests/test_events.py` |
| [Level 1 and 2 read as L3V2](#conversion) | `io.py` | `sbml.read_document` | `tests/test_events.py` |
| [Long sums and products](#conversion) without a recursion limit | `astutil.py` | `jaxmath._operands` | `tests/test_events.py` |

## Events

**In sbmlode** the generated diffrax code of a model with events contains the whole event engine: the functions of the triggers, delays, priorities and assignments of the model, and the integration loop, the queue of scheduled executions and the cascade of executions at one time.

**In sbml2jax** the work is split as the rest of the package is: the generated module contains only what belongs to the model, the engine is library code in `model.py`, the same for every model.

- `jaxmath.trigger_root` writes the continuous root function of a trigger, positive where it holds, with the rules of `events.trigger_root` of sbmlode: a relation is a difference (`a > b` is `a - b`), `and` the minimum, `or` the maximum, `not` the negation, `xor` and `implies` as combinations of them. sbmlode builds a libsbml formula tree and prints it; sbml2jax writes the JAX source directly, as `translate` does.
- `analysis.py` reads every event into an `EventInfo`: the trigger as a condition and as a root function, `initialValue`, `persistent`, `useValuesFromTriggerTime`, delay, priority and the assignments. An assignment targets a state or a constant (`EventAssignment`).
- `codegen.py` writes `EVENTS`, `EVENT_INITIAL_VALUES`, `EVENT_PERSISTENT`, `EVENT_USE_TRIGGER_VALUES`, `EVENT_WIDTH` and the functions `event_triggers`, `event_conditions`, `event_priorities`, and per event its delay, values and assignment, selected with `jax.lax.switch` as in sbmlode (`event_delay`, `event_values`, `event_assign`).
- `model.py` takes over the engine of the template: the root finder `ChangeBisection`, the queue `Queue`, the search of the exact time of a change (`_first_change`), the execution of the events due by priority with a cascade (`_execute_events`), and the integration from change to change (`_integrate`), all in the loops of `equinox.internal`, so `jax.jit`, `jax.vmap` and `jax.grad` work, and the derivative includes the shift of an event time. The loop kind follows the adjoint, as in sbmlode.

**Differences from sbmlode:**

- *Amounts are states.* sbmlode integrates a species in concentration as a concentration and rescales it with the sizes before and after an event which changes the size of its compartment. In sbml2jax the state of such a species is its amount, so a change of the size keeps the amount by itself. An event which assigns a concentration sets the amount to the value times the size after the event, as sbmlode divides by the size after the event. Only a species with a rate rule in concentration, whose state is its concentration, is rescaled as in sbmlode.
- *Segments.* sbml2jax runs the engine within each [segment](simulation.md#segments) of a timecourse: the changes of a segment (a dose) are applied at its start, then the triggers are evaluated, since a change can turn a trigger. sbmlode has no segments.
- *Start time.* The simulation starts at `ts[0]`, not at 0.
- *Outputs.* sbmlode returns the states, the assigned values and the constants at the output times; sbml2jax evaluates its `outputs` (every SBML quantity, species in their declared quantity) at each output time with the constants of that time, which events change.
- *Limits* are fields of `SolverSettings` (`max_segments`, `max_pending`), the cascade limit `MAX_CASCADE` and the root tolerances `ROOT_TOLERANCE`, `ROOT_WINDOW` are constants of `model.py` with the values of sbmlode.

## Output times which may be traced

**In sbmlode** `simulate(ts)` is compiled with `equinox.filter_jit` for the number of output times; the times themselves are traced.

**In sbml2jax** `JaxModel.simulate` had computed in Python which output times belong to which segment, so `ts` and the segment ends had to be concrete, and a traced `ts` raised a `TypeError`. Now every integration saves at `jnp.clip(ts, start, end)` and the values of a segment are selected with masks (`jnp.where`), as sbmlode does it within its event loop. Only the number of output times and of segments is static: `jax.vmap` batches patients with their own sampling times, and a compiled simulation runs for other times without a new compilation. Decreasing output times or segment ends raise an `equinox.EquinoxRuntimeError`.

## Solver

- **`Chord`** (`model.Chord`): diffrax's `VeryChord` takes a ratio of two increments above 2 for a divergence. For a stage whose prediction is exact, e.g. of a rate which is almost constant, both increments are rounding errors, the ratio is random, and every step can be rejected ([diffrax issue 782](https://github.com/patrick-kidger/diffrax/issues/782)). `Chord` also ends at an increment below 1 % of the tolerances. sbml2jax uses it for every implicit solver (`_solver`), sbmlode for its default solver.
- **Largest step** `SolverSettings.max_step`: by default the distance of the output times, so that a trigger which holds for a while is not stepped over.
- **Steps at the output times**: without events, the steps end at the output times (`step_ts`), whose values are those of the solver, not of its interpolation, which is of lower order. With events the values are interpolated, as in sbmlode, since `step_ts` differentiates the start of an integration, an event time, wrongly ([diffrax issue 772](https://github.com/patrick-kidger/diffrax/issues/772)).
- **Adjoint** `SolverSettings.adjoint`: `RecursiveCheckpointAdjoint` (reverse mode, the default), `ForwardMode` (forward mode, `jax.jacfwd`), `DirectAdjoint` (both). sbml2jax takes the name of the class, like `solver`, so the settings stay a frozen dataclass of plain values.

## Conversion

- **Rate rule of a stoichiometry.** A species reference with an id and a rate rule is a state, its rate the rule; before, sbml2jax raised `UnsupportedError`. Assignment rules, initial assignments and events of stoichiometries were supported already.
- **Defaults of libroadrunner.** A compartment without a size has the size 1 (before: NaN with a warning), a reaction without a kinetic law has the rate 0 and is an output (before: it was left out with a warning).
- **Level 1 and 2** are converted to level 3 version 2 by libsbml (`setLevelAndVersion`) when the file is read, so the analysis sees the semantics of level 3 only.
- **Long sums and products.** libsbml reads the formula `a + b + c + ...` as a chain of binary nodes, one level per term. `jaxmath._operands` reads a chain of one associative operator (`+`, `*`, `and`, `or`) with a stack, as `astutil` of sbmlode does, so a sum of thousands of terms is translated; other math nested deeper than the recursion limit of Python raises an `UnsupportedError` instead of a `RecursionError`.

## Changes of sbml2jax

Every file which the adoption changed, and what was there before.

| file | before | after |
| --- | --- | --- |
| `src/sbml2jax/jaxmath.py` | `translate` recursive on every node | `translate` calls `_translate`, which flattens associative chains (`_operands`); `RecursionError` becomes `UnsupportedError`; new `trigger_root` |
| `src/sbml2jax/sbml.py` | level 1 and 2 read as they are | converted to L3V2 |
| `src/sbml2jax/analysis.py` | events raised `UnsupportedError`; a rate rule of a stoichiometry raised; a compartment without a size was NaN; a reaction without a kinetic law was left out | `EventInfo`, `EventAssignment`, `add_event`, `event_target`, `ModelSystem.events`; the rate rule is a state; size 1; rate 0 |
| `src/sbml2jax/codegen.py` | the module without events | `EVENTS` in every module; for a model with events the event constants and functions and `import jax`; helpers `_expr_function`, `_event`, `_event_functions`, `_switch` |
| `src/sbml2jax/model.py` | output times and segment ends concrete (`TypeError` otherwise), segments selected in Python, `SaveAt(ts=...)` without `step_ts` and without `dtmax`, `VeryChord` of diffrax, the constants of the start for all output times | output times and segment ends may be traced (masks, `SaveAt(subs=...)`), `step_ts` and `dtmax`, `Chord`, constants per output time, event engine, `SolverSettings` with `max_step`, `adjoint`, `max_segments`, `max_pending`; a change of an unknown name raises `KeyError` before the simulation |
| `src/sbml2jax/testsuite/runner.py` | time limit with `signal.alarm`, which fails on Windows | the time limit only where `signal.alarm` exists; the cases run on Windows |
| `examples/verify_model.py` | a dose required | `roadrunner_outputs` without a dose for a model without one |
| `pyproject.toml` | `diffrax>=0.6.2`, `equinox>=0.11.10`, `numpy` a runtime dependency | `diffrax>=0.7.2` (`Event` with a root finder), `equinox>=0.13`, `optimistix` (root finders), `numpy` only in the `testsuite` extra |
| `docs/content/examples/absorption.py` | | `EVENTS = ()` |
| `tests/test_jit.py` | traced output times raise | traced and batched output times equal the eager simulation, compiled once; decreasing times raise |
| `tests/test_events.py` | | new, see [Contributing](../development.md#tests-of-sbml2jax) |
| `notebooks/walkthrough_testsuite.ipynb`, `tests/test_walkthrough.py` | | runs the SBML test suite locally and writes the report |
| `testsuite/results.json`, `docs/testsuite.md` | the results before the adoption | regenerated by a run of the whole suite, see [Results](#results) |

**Effects on existing simulations.** The values of a model without events differ from before only within the tolerances of the solver: the steps end at the output times, and the largest step is the distance of the output times. The apixaban, glimepiride and dapagliflozin models pass the verification against roadrunner (`tests/test_models.py`) unchanged, and the gradients agree with finite differences. A simulation with very few, far apart output times takes the same steps as before; with many output times the largest step can add steps.

## Results

The whole SBML test suite 3.5.0 after the adoption, against the results before it (commit `3fc77d5`):

| | pass | fail | unsupported | skip |
| --- | ---: | ---: | ---: | ---: |
| before | 1001 | 2 | 655 | 165 |
| after | 1442 | 20 | 196 | 165 |

No case which passed before fails now; 441 cases went from unsupported to pass, 18 from unsupported to fail. Of the 20 failures, 11 are stochastic tests of events with the same priority, whose order SBML leaves to chance and sbml2jax executes in the order of the model (sbmlode excludes them as not deterministic), 4 have a trigger which holds shorter than a step of the solver and pass with a smaller `max_step` (01511, 01580, 01594, 01660), 3 change a species and its compartment in one event (01506, 01779, 01780, open), and 2 have a parameter named `time` (01820, 01821, as before). See [Conversion issues](conversion-issues.md).

## Not taken over

- **Algebraic rules** and **`delay()`**: sbmlode does not support them either.
- **`rateOf` of an assigned variable** or of an expression: not supported in sbmlode either.
- **Triggers without a continuous root function** (an equality `time == 1`, a boolean variable, a `piecewise`): not supported in sbmlode either.
- The **other formats** of sbmlode (python with scipy, julia, R, typst, LaTeX, markdown) and the **units and names** in the code, which do not belong to the conversion to JAX.
