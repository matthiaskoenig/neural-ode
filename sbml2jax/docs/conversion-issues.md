# Conversion issues

What the current version does not convert, or converts with a loss. Each item
raises `UnsupportedError` with the feature name, so it shows up as a failure
reason in [the test suite report](testsuite.md).

The numbers of the cases of the SBML test suite (3.5.0) per reason are in
[the test suite report](testsuite.md). Events and rate rules of species
references are supported since the adoption of the functions of sbmlode, see
[Adopted from sbmlode](sbmlode.md).

## Not supported

- **Event triggers without a continuous root function**: an equality
  (`time == 1`), which holds at a single point, or a boolean which is no
  relation or logical operator (a boolean variable, a `piecewise`). The
  integrator finds a trigger as the root of a continuous function.
- **Algebraic rules.** They would need a DAE or nonlinear solve. They are
  rare in PK/PD models.
- **The delay csymbol.**
- **Fast reactions** (level 2).
- **rateOf** of an assignment rule target, and rateOf in initial values
  (initial assignments).

## Known failures

- **Events with the same priority** at one time are executed in the order of
  the model. SBML leaves their order to chance, and 11 stochastic cases test
  statistics of random orders (00952, 00964, 00965, 01466, 01588, 01590, 01591,
  01599, 01605, 01626, 01627). A differentiable simulation is deterministic;
  sbmlode excludes these cases as well.
- **A species and its compartment changed by one event** (01506, 01779,
  01780): open, the amount after such an event is not yet right.

- **A trigger which holds shorter than a step** of the solver can be stepped
  over: the integrator evaluates the triggers at the ends of its steps, which
  are at most `SolverSettings.max_step` long, by default the distance of the
  output times (case 01660: the trigger holds for 0.5 time units, the output
  times are 1 apart; also 01511, 01580, 01594). A smaller `max_step` finds it.
  sbmlode has the same limitation.

- **An SBML id `time`** (cases 01820, 01821) collides with the time column of
  the simulation results in the test harness. roadrunner fails these cases for
  the same reason, sbml2cellml lists the same issue.

## Behaviour to be aware of

- **Elements without math** (rules, kinetic laws, initial assignments) are
  ignored with a warning, as the SBML specification requires.
- **The avogadro csymbol** is 6.02214179e23, the value of the SBML Level 3
  specification, not the exact SI value of 2019.
- **Units are not converted.** Numbers are used as they are, as in
  roadrunner.
- **Species without an initial value** and parameters without a value are
  NaN, with a warning. The apixaban model has two unused parameters of this
  kind (`LI__Vmem`, `GU__Vapical`).
- **Real powers of a negative base are not NaN.** `power(x, y)`, `root` and
  `sqrt` with a non-integer exponent are not defined for a negative base, and
  roadrunner returns NaN. sbml2jax returns the value at zero instead (0 for a
  positive exponent), with a zero derivative; for a positive base nothing
  changes, and integer exponents are the plain power for every base. The
  reason is the gradient: an implicit solver evaluates the right-hand side
  slightly below zero for a quantity which is zero, for example a
  concentration before the dose. It rejects such a step, so the simulation is
  correct, but the NaN of the rejected step turns every gradient through the
  solve into NaN. This was found with the dapagliflozin model (a Hill term
  `Cki_plasma_dap^KI__RTG_gamma` with exponent 2.8), whose outputs matched
  roadrunner while all gradients were NaN. An exponent which is a parameter is
  checked during the simulation: an integer value gives the plain power.
- **Constraints** are ignored, with a warning.
- **Changes during a simulation** (`Segment.changes`) set states or constants
  directly. Initial assignments are not evaluated again, which matches
  roadrunner when a value is set during a timecourse.
