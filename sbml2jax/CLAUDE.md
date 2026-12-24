# CLAUDE.md

This file provides guidance when working with code in this repository.

## Project

`sbml2jax` generates differentiable JAX code for the ODE system of an SBML
model and simulates it with diffrax. It is work package 1 of the M.Sc. thesis
"Hybrid neural-network ODE models for PK/PD" (supervisor Matthias König): the
mechanistic baseline into which work package 2 puts neural networks. The
structure follows [sbml2cellml](https://github.com/matthiaskoenig/sbml2cellml).
Python >= 3.11 (3.11 for Colab; `.python-version` is 3.13, CI tests 3.13 and 3.14), packaged with hatchling (version in `src/sbml2jax/__init__.py`),
environment pinned by `uv.lock`. Runtime dependencies: `python-libsbml`, `jax`,
`diffrax`, `equinox`, `rich`; the `testsuite` extra adds `libroadrunner` (the
reference simulator), `pandas`, `requests`, `matplotlib`.

## Repository

`sbml2jax` is a module of the monorepo `matthiaskoenig/neural-ode`; this
directory is a self-contained package (own `pyproject.toml`, `uv.lock`, tests).
Run all commands below from `sbml2jax/`. CI: `.github/workflows/sbml2jax.yml`
at the repository root (`working-directory: sbml2jax`, runs only on changes
under `sbml2jax/`); pre-commit: `.pre-commit-config.yaml` at the root.

## Commands

```bash
uv sync --extra dev
uv run pre-commit install

uv run pytest                                  # unit tests + pinned models against roadrunner
uv run pytest tests/test_models.py             # every model of models.toml (downloads once)
uv run pytest tests/test_events.py             # events, traced times and the defaults, no network
tox r -e ruff                                  # lint and format check
SBML2JAX_TESTSUITE=1 tox r -e testsuite        # gate: no regressions against testsuite/results.json

uv run sbml2jax model.xml -o model.py          # write the JAX module of a model
uv run python examples/verify_model.py apixaban # a model of models.toml vs roadrunner, gradient check

uv run sbml2jax-testsuite run                  # full SBML test suite (~40 min on 2 CPUs), writes testsuite/results.json and docs/testsuite.md
uv run sbml2jax-testsuite run 00001 00950      # selected cases, merged into the results
uv run sbml2jax-testsuite report               # rerender docs/testsuite.md
```

## Architecture

The pipeline is `sbml.read_document` -> `analysis.analyse` -> `codegen.generate`
(`convert.convert_sbml2jax`), the generated module is loaded with
`convert.load_module` and wrapped by `model.JaxModel`.

- `sbml.py`: reads the SBML file with libsbml, flattens comp models
  (`flatten comp` conversion), expands function definitions
  (`expandFunctionDefinitions`), converts level 1 and 2 to L3V2. Afterwards
  the model is core SBML level 3.
- `jaxmath.py`: `translate(ast, resolve, rate_of) -> Expr` walks a libsbml
  `ASTNode` into the source of a `jnp` expression and collects the identifiers
  it uses (`Expr.deps`). Formulas are never printed and reparsed. piecewise ->
  nested `jnp.where` (no otherwise: NaN), relations chained with
  `logical_and`, `log` with one argument is log10, `factorial` via `gammaln`,
  `rem` -> `fmod`, `quotient` -> `trunc`. Powers and roots with a
  non-integer exponent go through `_power`: the value at zero for a base <= 0
  (double `jnp.where`), so a solver stage slightly below zero gives no NaN
  gradient. A chain of one associative operator (`+`, `*`, `and`, `or`) is
  read with a stack (`_operands`), so a sum of thousands of terms has no
  recursion limit; deeper other nesting raises `UnsupportedError`.
  `trigger_root` is the continuous root function of an event trigger
  (relation -> difference, and/or -> min/max). delay, lambda, unexpanded
  function calls raise `UnsupportedError`.
- `analysis.py`: `analyse(model) -> ModelSystem`, the work libcellml's
  analyser does in sbml2cellml. Every identifier has one role during the
  simulation: state (`y`), constant (`c`) or computed (assignment rules,
  concentrations, reaction rates, derivatives `d_<state>`). A species which no
  rule determines has an amount `<id>_amount` (the id itself with
  `hasOnlySubstanceUnits`), which is the state when reactions change it and a
  constant otherwise; its concentration is `amount / compartment`, so a
  changing compartment keeps the amount as SBML requires. A rate rule species
  integrates its value as is. Reaction terms are `stoichiometry * rate`
  (reactants negative, boundary species excluded), times the conversion
  factor. Local parameters are `<reaction>_<id>`. The values at the start
  (`ModelSystem.initial`) are initial assignment > assignment rule > attribute;
  the attributes are the inputs `p`, so gradients reach every number of the
  model, also through initial assignments (they are not evaluated by libsbml
  as in sbml2cellml, which would cut the gradient). rateOf is resolved to the
  derivative of a state, `(dA/dt - S * dC/dt) / C` for a concentration, 0 for a
  constant. A model without ODEs gets a constant `dummy_state`. Events
  (`EventInfo`): trigger, root function, delay, priority, flags and
  assignments to states or constants; a species in concentration is assigned
  as amount = value * size after the event, a rate rule species in
  concentration is rescaled. A stoichiometry with a rate rule is a state.
  Defaults as libroadrunner: a compartment without size 1, a reaction without
  kinetic law rate 0. Not supported: algebraic rules, delays, fast reactions,
  rateOf of rule targets and in initial values, triggers without a continuous
  root function (see `docs/conversion-issues.md`).
- `codegen.py`: writes the module: `INPUTS`, `INPUT_VALUES`, `STATES`,
  `CONSTANTS`, `OUTPUTS`, `SPECIES`, `initial(p, t)`, `rhs(t, y, c)`,
  `outputs(t, y, c)`, `EVENTS`, and for a model with events the event
  functions (`event_triggers`, `event_conditions`, `event_priorities`, and per
  event with `jax.lax.switch`: `event_delay`, `event_values`, `event_assign`).
  `order` emits only the definitions a function needs, in topological order,
  and raises `CodegenError` on cycles. The generated code is a fixed contract
  read by `model.py` and the test suite runner.
- `convert.py`: `convert_sbml2jax(sbml_path, module_path=None) -> source`,
  `load_module(path=..., source=...)`.
- `model.py`: `JaxModel(eqx.Module)` with the inputs `p` as only array field
  and the module static; `jax.grad` of a loss of `simulate` is the gradient
  w.r.t. all inputs. `simulate(ts, segments, settings)` solves with diffrax
  (`Kvaerno5` with the `Chord` root finder, `PIDController` with `dtmax` the
  spacing of the output times); a `Segment` restarts the integration with
  changes of states or constants (dosing). `simulate_states` returns the
  states (the ODE state vector in the order of `STATES`) and the constants at
  the output times, from which `simulate` computes `module.outputs`. Output times, segment ends and
  changes may be traced (masks with `jnp.where`, `SaveAt(ts=clip(ts, ...))`),
  only their number is static. Without events the steps end at the output
  times (`step_ts`). With events: an event engine in `equinox.internal`
  loops (`_simulate_events`, `_integrate`, `_execute_events`, `Queue`), a
  `diffrax.Event` on the change of the triggers with `ChangeBisection`,
  `_first_change` for the exact change; differentiable incl. event times.
  `SolverSettings.adjoint` chooses reverse/forward mode. `rhs` is the hook
  for hybrid models (work package 2). The functions adopted from sbmlode are
  listed in `docs/content/sbml2jax/sbmlode.md`.
- `variables.py`: `Names`, the identifiers of the generated module: SBML ids as
  they are, keywords and the reserved `t`, `y`, `c`, `p`, `jnp`, `jax`,
  `special` with a trailing underscore, derived names with numeric suffixes.
- `pinned.py`, `cache.py`: `PinnedModel` (url with `{ref}`, commit, sha256),
  `fetch` (download with urllib into `cache_dir()/models/<name>/<ref>/`, checksum
  verified after the download and on every cache hit, atomic rename, `ChecksumError`),
  `read_pinned` (TOML, one table per model). A branch instead of a commit has no
  checksum, warns and is downloaded on every call. A table with `path` (relative
  to the TOML file) is a `LocalModel`, a file of this repository, which `fetch`
  returns as it is.
- `cli.py`, `console.py`, `log.py`: command line, rich console, opt-in rich
  logging. Library code logs with `logging.getLogger(__name__)`, never prints.
- `notebooks/walkthrough.ipynb`: the pipeline step by step on one model
  (`MODEL` in its cell tagged `parameters`, default `absorption`): a table of
  `examples/models/models.toml`, whose `verification` table gives dose, end,
  output and parameter, or the id of an SBML test suite case, whose settings
  give the time and the output. It shows the code (`inspect.getsource`) and
  the result of each step, with the dependency graph of the `ModelSystem`
  (networkx, a subgraph around the output above 40 identifiers) in step 3 and
  ending with the comparison with roadrunner (the
  function of `examples/verify_model.py`) and, for a test suite case, with
  its expected results (the functions of `testsuite/runner.py` and
  `compare.py`). Nothing in it is specific to a model. It is the only source
  of the documentation page (`docs/walkthroughs.sh` executes it with the
  default); `tests/test_walkthrough.py` runs it for every model of
  `models.toml` and two test suite cases. Committed without outputs; a change
  of an interface it uses updates it.
- `notebooks/walkthrough_testsuite.ipynb`: runs the SBML test suite locally
  (`CASES`, `PROCESSES`, `RESULTS`, `REPORT` in its cell tagged `parameters`)
  and writes `testsuite/results.json` and `docs/testsuite.md`, as
  `sbml2jax-testsuite run` does; `tests/test_walkthrough.py` runs it for two
  cases into a temporary directory.
- `testsuite/`: `sbml2jax-testsuite run|report`. `cases.py` and `compare.py`
  are adapted from sbml2cellml (download of the suite 3.5.0 into
  `~/.cache/sbml2jax`, settings, `|value - expected| <= absolute + relative *
  |expected|` with the tolerances of the case). `runner.py` runs the stages
  `roadrunner`, `sbml2jax`, `jax` per case in spawned worker processes with a
  time limit (`TIMEOUT`, `signal.alarm`; not enforced on Windows), the JAX
  caches cleared after each case (bounded memory per worker), solver
  tolerances `RTOL`/`ATOL` 1e-9/1e-12;
  `results.py` (JSON, `regressions`, `improvements`), `report.py`
  (`docs/testsuite.md`, failures grouped by reason).

## Conventions

- `testsuite/results.json` (all 1823 cases) and `docs/testsuite.md` are
  generated and committed; `tests/test_testsuite_full.py` reruns 60 evenly
  spread passing cases (`gate_ids`) and fails on regressions. After converter
  changes rerun the full suite and commit the regenerated files.
  `CaseResult.category` is pass / fail / unsupported (conversion failed) / skip.
- Known conversion gaps are documented in `docs/conversion-issues.md`; fixing a
  gap updates the document and the results.
- Published models are never copied into the repository. `examples/models/models.toml`
  pins them (url with `{ref}`, commit, sha256, and the `verification` settings of
  `tests/test_models.py`, `examples/verify_model.py` and the walk-through);
  `pinned.fetch` downloads into `~/.cache/sbml2jax/models`. The example model
  `absorption` is in the same file with a `path`.
  A new model is a new table, no code. Nothing model specific (ids, doses) in the
  code or in the tests, only in that file. Tests without network use
  `docs/content/examples/absorption.xml` (`tests/conftest.py`). Generated
  modules go to the gitignored `examples/results/`.
- JAX runs in double precision (`jax_enable_x64` in `__init__.py`).
- Google style docstrings on modules, classes and functions (ruff `D`).
