# CLAUDE.md

This file provides guidance when working with code in this repository.

## Project

`hybridode` puts neural networks into mechanistic PK/PD models: work package 2 of
the M.Sc. thesis "Hybrid neural-network ODE models for PK/PD" (supervisor
Matthias König). The mechanistic model comes from `sbml2jax`, imported as a
package; this module adds data generation, networks and training. The variants
are `## Models` below and are described one page per model in
`docs/content/models/` at the repository root, with
`docs/content/models/index.md` as the overview and `docs/content/roadmap.md` as
the plan. The long working version with the open decisions is kept outside the
repository.
Python >= 3.11 (3.11 for Colab; `.python-version` is 3.13, CI tests 3.13 and 3.14), packaged
with hatchling (version in `src/hybridode/__init__.py`), environment pinned by
`uv.lock`. Runtime dependencies: `sbml2jax`, `jax`, `numpy`, `equinox` (networks
and models as one pytree), `optax` (optimizers), `diffrax` (ODEs with a network
as the right-hand side), `scipy` (the Sobol sampler of the search space of a study).

## Models

Eight variants, A to H, specified in the thesis documents; A to E exist, F to H
do not. One sentence each:

| | model | what it is |
| --- | --- | --- |
| A | mechanistic | the published ODE system, its parameters fitted to the data; no network, and the baseline every other variant is measured against |
| B | SimpleNN, pointwise | a network from time, dose and covariates to the observables at that time; no mechanism, no dynamics, no memory |
| C | SimpleNN, spline | a network from dose and covariates to the coefficients of cubic B-splines per observable, so one evaluation gives the whole curve |
| D | NeuralODE | a network as the right-hand side of an ODE on the observables, integrated from a fixed initial value; the dynamics are learned, the mechanism is not |
| E | LatentODE | the same with an ODE on a latent state with a fixed start, decoded to the observables (an encoder of the inputs only where an observable is an input) |
| F | PD observation | the mechanistic PK is kept and a network replaces the effect equations of the observation |
| G | PK dynamics | a network replaces single rate terms inside the mechanistic ODE system |
| H | coupled networks | several networks of the kinds of F and G in one model |

These letters are the numbering of the thesis and of every document, and the code
uses them: the variant ids are `a_mechanistic`, `b_simple_nn`, `c_spline`,
`d_neural_ode` and `e_latent_ode` (`setup.config.VARIANTS`), the run directory and
the `variant` of `run.json` are the id, and `hybridode train --variant` takes it. A is
the package `mechanistic/` behind its variant: it is fitted and not trained, so it has
no run of `tuning/`; `hybridode train --variant a_mechanistic` (`mechanistic/run.py`)
fits it and writes its run directory with the same record as the others (the network
file is read for its name only), and `evaluate` of a run of A is the step Model
evaluation of its walk-through. The old output form `grid` of the SimpleNN is deleted;
runs of the old variant names stay below `HYBRIDODE_RUNS` and are not loaded.

## The process

Every variant, A included, follows the same six steps, and every walk-through is
built along them, in this order and with these headings:

| step | what happens |
| --- | --- |
| 1 configuration | model, data, split, numerics, tuning, evaluation, display, in this order in the cell tagged `parameters`, every group read from a file of `configs/` (a group which is a table of the data file, split and numerics, has a comment and no key) |
| 2 model setup | the ODE model and, for B to E, the network are loaded and initialized: what the model is, before anything is fitted |
| 3 model data | Simulated Data or Study Data by `SOURCE`, outliers marked, the split, and for B to E the scaling |
| 4 model tuning | the parameters or the weights are determined on the training part, the setting is decided on the validation part |
| 5 model evaluation | the chosen model against the measured points of the test part, which is touched here and in no other step |
| 6 report | the summary report of the variant |

The headings of a walk-through are `Configuration`, `Model setup`, `Model data`, `Model tuning`,
`Model evaluation` and `Report`. The source layout is not renamed for this: `data/`, `setup/`,
`tuning/`, `evaluation/` are the data and the three parts of a model, `reporting/` the report, and
the six steps are the course of a walk-through through them; do not tidy it up.

Step 4 is the one place where the two model classes keep their own words. For A
it is **model fitting**, a multistart on the cost of the training curves, and then
**model validation** in the classical pharmacometric sense: the fitted model is
simulated on the validation curves, which decides whether the fit is accepted and
which fit strategy holds. For B to E it is **training**, one trial, and then
**selection**: the checkpoint, the loss and the hyperparameters on the validation
patients, over the trials of a study. Both are model tuning, and the sub-headings
of a walk-through (`Model fitting` and `Model validation`, `Training` and `Selection`) say
which of the two it is.

The split is `train`, `valid` and `test` in both columns, with the same fractions
and the same seed, so that A and the networks of one case are fitted on the same
patients. This deviates from apixaban 0.7.0, which splits by scientific question
(interactions, repeated doses, populations, limitations) and has no test set at
all. The deviation is deliberate and recorded in the thesis documents; the
reproduction of the published fit is the one exception and keeps the kinds of
0.7.0.

Two rules follow from this and hold everywhere: no figure and no measure selects
observables, the whole output vector is shown; and no number which enters a
comparison of variants comes from a run with a reduced patient or study count.

## Repository

`hybridode` is a module of the monorepo `matthiaskoenig/neural-ode`; this
directory is a self-contained package (own `pyproject.toml`, `uv.lock`,
tests). `sbml2jax` is a path dependency on `../sbml2jax` (`[tool.uv.sources]`);
never import files of it directly. Run all commands below from `hybridode/`. CI:
`.github/workflows/hybridode.yml` at the repository root
(`working-directory: hybridode`, runs on changes under `hybridode/` or `sbml2jax/`);
pre-commit: `.pre-commit-config.yaml` at the root.

## Commands

```bash
uv sync --extra dev
uv run pre-commit install

uv run pytest          # unit tests (pytest-xdist, one worker per core, at most four)
tox r -e ruff          # lint and format check

uv run hybridode generate configs/data/absorption.toml                      # simulate the panel of the data
uv run hybridode train configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml # generate if missing, train, evaluate
uv run hybridode evaluate <run directory>                  # the trained run on the test patients, once the model is chosen
uv run python examples/simple_nn_surrogate.py configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml ../docs/content/images/simple-nn-surrogate-fits.png
```

## Structure

- `configs/`: a run is two TOML files, read by `src/hybridode/data/config.py` and `src/hybridode/setup/config.py`:
  `configs/data/` (`DataConfig`, `read_data_config`: SBML model, times, dose,
  covariates, observables with noise, population, seed, the `[split]` (fractions and
  seed of the split into `train`, `valid` and `test`, the same for A and every network of the case) and
  `[numerics]` (`rtol`, `atol`, `max_steps` of the solver of every model which solves the ODE, A, D and E
  alike; `[simulation]` has the tighter tolerances which generate the data); `times` is a list or
  `{ start, stop, step }`; an observable with `cumulative = true` is an amount which cannot
  decrease, which only the structure check reads and the dataset hash ignores; the dataset hash
  depends on the rest only and on the split, not on the numerics) and `configs/networks/` (`LearningConfig`,
  `read_learning_config`: `[network]` and `[training]`, with the options
  `loss` (`nll` default, `mse`, `mse_log`), `weight_decay` (AdamW on the weight matrices,
  0 default), the knobs of the tuning `warmup` (fraction of the Adam steps with a rising
  learning rate, 0 default), `select` (`objective` default or `mse`: what chooses the checkpoint
  on the validation patients), `noise` (`free` default or `fixed`: the error model is the noise
  of the data and not trained), `[training.weights]` (weight of an observable in the loss by
  name) and `output_scale` in `[network]` (factor on the last layer at initialization; without it
  each variant keeps its own start), `basis_functions` of C (12 default), `seed` (default the seed of the data),
  and for the variants which solve an ODE `latent_size` of E (8 default) in
  `[network]` and `horizons` in `[training]` (the former `time_input` is an error: the time is never an input of a network); the tolerances of the solver are not in the network file, a
  file which has them is an error).
  A network file never names a variant: it describes the network and its training
  only, and the same file serves every variant, which is what makes the variants
  comparable. `networks/mlp_64x3_nll.toml` is the reference; a sibling names in its file name
  how it differs from it, and its header says so as the first thing:

  | file | data | width x depth | Adam / L-BFGS | loss |
  | --- | --- | --- | --- | --- |
  | `mlp_64x3_nll.toml` | `apixaban` | 64 x 3 | 4000 / 300 | `nll` |
  | `mlp_64x3_mse.toml` | `apixaban` | 64 x 3 | 4000 / 300 | `mse` |
  | `mlp_32x2_nll.toml` | `absorption` | 32 x 2 | 1500 / 100 | `nll` |

  `data/absorption.toml` with `networks/mlp_32x2_nll.toml` is the small test
  model (`docs/content/examples/absorption.xml`), on which the tests and the
  walk-throughs run; `data/apixaban.toml` with `networks/mlp_64x3_nll.toml` the
  SimpleNN-Surrogate of the documentation. The file name is part of the run
  directory (`<data>/<network>/...`), so renaming one makes earlier runs harder to
  find.
  `configs/studies/` (`StudiesConfig`, `read_studies_config` in `data/studies.py`)
  describes a dataset of clinical studies in a local copy of a model repository.
  Runs and studies which were made before `[split]` and `[numerics]` existed are left behind: their
  `data.toml` has the fractions in `[population]` and their `network.toml` the tolerances, and they are not
  loaded any more (they stay below `HYBRIDODE_RUNS` and are never mapped).
  `configs/evaluation/layer1.toml` (`Layer1`, `read_layer1` in `evaluation/layer1.py`) holds the measures of
  layer 1 of the evaluation protocol with their format, the thresholds of the fold errors and of the
  coverage, the floor of the ratios and the checks of the structure: `evaluate` and `split_metrics`
  compute with it, the notebooks print it and define no list of their own. It configures which measures
  are computed, never which observables are shown.
- The source is the data and the three parts of a model, and the parts import in one
  direction only: `data/` knows nothing of the rest, `setup/` imports `data/`, and
  `tuning/` and `evaluation/` import `setup/` and `data/` but not each other, `mechanistic/` imports `data/` and
  `shared/` and, for its run directory, `setup/runs.py` and `setup/config.py` (`run.py`), and `reporting/` imports all of them and is imported by none. What both
  need lives in `src/hybridode/shared/`, which imports at most `data/`: `metrics.py` (`rmse`,
  `nrmse`, `r2` and `panel_metrics`, which names the part of the split it was computed on)
  and `plotting.py` (colors, style, saving), and the measures and figures of the fit of the data of a `FitData`,
  `fit_metrics.py` (`residuals`, `objective`, `fit_tables`: the three tables of 0.7.0 per kind, observable and mapping, with
  the weights, `RMSE_w`, AIC and BIC, `GMFE` and `AFE` named as in 0.7.0, which is the opposite of `fold_errors`, and the truth
  columns for simulated data) and `fit_plots.py` (goodness of fit, Bland-Altman, residual boxplot, time courses). Only what
  several parts use goes there. Their tests are `tests/test_fit_metrics.py`.
  - `src/hybridode/setup/`: what a model is made of, `config.py` (`LearningConfig`,
    `read_learning_config`, `VARIANTS`, `TRAINED`), `mlp.py` (`mlp`, `ACTIVATIONS`),
    `scaling.py` (`Scaler`, numpy constants which are saved but not trained),
    `error_model.py` (`ErrorModel`, the noise of the measurements), `checkpoint.py`
    (`save_weights`, `load_weights`), `ode.py` (`integrate`: solves
    `dy/dt = field(t, y, args)` with diffrax `Tsit5` and an adaptive step size,
    differentiable and traceable, so a network can be the right-hand side; the only
    place of the module which knows diffrax; `use_solver` swaps `Tsit5` for `Dopri5` and
    `count_evaluations` counts the evaluations of the right-hand side, both context managers),
    `numerics.py` (`strict_network`, `scaled_difference`: a network at a tenth of the tolerances
    and the difference of two predictions in units of the scale), `load.py` (the model of a run, from the
    files of its directory), `runs.py` (the run directories), and the subpackages `nn/`
    and `variants/` below. Its tests are `tests/test_setup_networks.py` and
    `test_setup_ode.py`, small problems which need neither a model nor a network connection.
  - `src/hybridode/tuning/`: what the training minimizes and how it runs, and where the
    setting is chosen on the validation patients: `objective.py` (`gaussian_nll`,
    `mean_squared_error`, `objective`), `fit.py` (`FitSettings`, `fit`, `is_trainable`),
    `seeds.py`, `train.py` (a run, which ends with `diagnose`), `diagnostics.py` (`diagnose`:
    `metrics.json` with the errors on the training and validation patients, the gap between
    them and the trained error model, and `learning.png`; the numbers are optimistic, because
    the model is chosen on them). A run never uses the test patients: the training and the
    choice of the checkpoint see the `train` and `valid` parts, and `run.json` records the
    number of patients of each part and the step of the chosen checkpoint. Its tests are
    `tests/test_tuning_fit.py` and `tests/test_diagnostics.py`.
    On top of a run is the study, the unit of the tuning protocol (`configs/tuning/`, one file
    per study; `configs/studies/` is the clinical studies of `data/`): `space.py`
    (`TuningConfig`, `read_tuning_config`: goal, budget, the sampled quantities with their role
    and the fixed ones, named like the keys of a network file, or `numerics.<key>` for a quantity of the
    `[numerics]` of the data file, which a trial then overrides (`data.config.override_data_config`);
    `override_budget` changes the trials and the time of a file and nothing else; `sample`: a scrambled Sobol
    sequence, the same trials for the same seed and a budget which only extends them),
    `study.py` (`run_study`: one run per trial in `<runs>/<data>/<network>/studies/<variant>/<study>-<time>/trial-NNN`
    with `study.json`; a trial which fails is classified, `nan`, `step_limit` or `timeout`, and
    counted, any other error is raised; the time limit is checked at the evaluations of the
    training, a step is never interrupted; a trial starts from the text of the network file, which
    `setup.config.override_learning_config` changes), `numerics.py` (solver steps and the
    self-consistency at a tenth of the tolerances of a trained D or E, recorded in every
    trial), `learning_curve.py` (`learning_curve`: the validation and training loss over a
    share of the training patients, nested shares, validation patients fixed, test patients
    unused; `plot_learning_curve`), `repeat.py` (the best trial over seeds, `repeat-NNN.json`), `study_plots.py` (one
    figure per sampled quantity and the learning curve of every trial) and `record.py` (the
    launch record `record.md`, of which only the verdict is given by the user). The templates
    of the rounds of the protocol are the files of `configs/tuning/`. Its tests are
    `tests/test_tuning_study.py`.
  - `src/hybridode/evaluation/`: `evaluate.py` (`evaluate`, the only place which predicts the
    test patients: adds `test` and `evaluation` to `metrics.json`, writes `report.md`, the three
    tables `metrics.tsv`, `metrics_observables.tsv` and `metrics_mappings.tsv` of `shared/fit_metrics.py` per
    kind (training, validation, test) and the figures `goodness_of_fit.png`, `bland_altman.png`,
    `residual_boxplot.png`, `curves.png` (a row for every observable, `N_PATIENTS` columns), `test_fits.png` and `curve_parity.png`; `split_metrics` is the one
    set of measures for every part of the split, and only measured points are evaluated: RMSE, MAE, fold
    errors, coverage, AUC, Cmax, tmax, the noise floor of the generating model with the skill against it, and
    for simulated data the error against the truth at the measured points and, apart, the curve error
    `rmse_curve` and its relatives on all sampling times), `figures.py` (where and how a model is wrong, from the test patients: error over time and over each input, calibration of the error model, AUC/Cmax/tmax parity, best, median and worst patient, scans of the inputs against the mechanistic model, the spread over seeds; for models which solve an ODE the solver steps, for the latent ODE the initial latent state against the inputs, for the Neural ODE the learned field against the derivative of the simulated curve; written by `evaluate`, the scans only where the model file is found), `pkpd_metrics.py` (AUC,
    Cmax, tmax, share of negative predictions: the measures of the curve which PK and PD read;
    `structure_checks`: share of patients with a drug before the dose and, for observables with
    `cumulative = true` in the data file, with a decreasing cumulative amount), `solver_checks.py`
    (evaluations of the right-hand side counted per patient, the change of the prediction at a
    tenth of the tolerances, the swap of the solver to `Dopri5`, and `runtime`: time per
    prediction and per gradient, memory only where the device reports it),
    `information.py` (the error model fitted afterwards to the training residuals, the same kind
    of likelihood for every model; AIC and BIC in three versions, `_nll` (the likelihood of that error model),
    `_fit` (0.7.0: n ln MSE + 2k) and `_sd` (squared residuals over the known sd + 2k), reported and never used to choose), `report.py`
    (the markdown report, with the definitions beside the numbers and what it does not hold),
    `summary.py` (`summarize`: mean and spread over the runs of fresh seeds, which the walk-through
    trains, because `evaluation/` does not import `tuning/`) and `plots.py`. The general formulas
    (`mae`, `fold_errors`, `coverage`, `skill_score`) are in `shared/metrics.py`. Its tests are
    `tests/test_metrics.py`, `tests/test_evaluation.py` and `tests/test_solver_checks.py`.
  - `src/hybridode/reporting/`: what is written down once the setting is chosen, `summary_report.py`
    (`write_report`: a `.md` and a `.json` file of a variant from the study which chose the
    setting and the final runs with fresh seeds: record, trials, the best trial over seeds, the
    learning curve, and the measures on the test patients and, marked optimistic, on the training
    and validation patients, the information criteria, solver and cost, as mean and spread over the
    seeds; the figures of the study and of the first final run are copied next to it and linked, and the error on the parts of the split and the learning curve over the data are drawn; `combine_reports` puts the reports of several forms into one with a table on top). The reports are files `hybridode/.reports/<data>--<network>--<variant>--<time>.md` (and `.json`, and its figures as
    `...--<figure>.png`), in a folder which git
    ignores (`.gitignore`; `reports_dir`: `HYBRIDODE_REPORTS` overrides it, which the tests use; an
    installed package writes below `HYBRIDODE_RUNS`),
    and a report is never overwritten. `summarize` in `evaluation/` gives the numbers; the report
    of a single run stays `report.md` of `evaluation/`. Its tests are `tests/test_reporting.py`.
- `src/hybridode/mechanistic/`: the mechanistic model as a model to fit, not trained or tuned: `predict.py`
  (`Predictor`: the prediction of every point of a `FitData`, one compiled `vmap` per group of runs, differentiable),
  `objective.py` (`Objective`: the cost of the training curves, half the sum of the squared weighted residuals, on the
  logarithm of the parameters between their bounds, with `value_and_grad`), `optimize.py` (`fit`: multistart L-BFGS-B,
  `FitResult.write` gives `optimization_result.tsv`), `identifiability.py` (profiles, `classify`, `profile_table`,
  `fisher_table` with `adjoint="ForwardMode"`, `recovery_table` for simulated data), `stages.py` (`Stage`,
  `stages_of_studies`: the fits of the published model, `PK` then `PD`, from `stage` of `[fit.parameters.<id>]`;
  `reproduction`: our simulation against the prediction the authors published; `read_published_fit`) and `plots.py` (traces,
  waterfall, profiles, cost bar, recovery). The fitted inputs are `[fit.parameters.<id>]` of the data file (`FitParameter`: bounds,
  start, `log`, `stage`), `stages_of_panel` (the same stages for Simulated Data: an observable names its
  stage in `fit` of `[observables.<id>]`) and `strategy.py` (`fit_stages`, `validate`, `choose`: model validation, see
  below), `run.py` (`fit_run`: the run directory and record of variant A, which `hybridode train --variant a_mechanistic` writes) and `report.py` (`write_fit_report`: step 6 of A). `[fit] strategy` of the data file is `sequential` (default: the stages in order, as 0.7.0) or `global` (all
  parameters against all curves, `stage` and `fit` ignored); it belongs to the definition of the fit and is not part
  of the dataset hash. Its tests are `tests/test_mechanistic.py` (absorption, a fit of three parameters),
  `tests/test_stages.py` and `tests/test_strategy.py`.
- Model validation (`mechanistic/strategy.py`): the fitted model is simulated on the validation curves; the fit is
  accepted if the weighted error there is at most `VALIDATION_RATIO` times that on the training curves, and of the
  strategies which were fitted (`COMPARE_STRATEGIES`) the accepted one with the lowest validation error holds; the
  decision is written to `validation.json`. The validation part never decides what the test part reports again.
- `src/hybridode/data/`: `study_split.py` (`split_studies`: the study data into `train`, `valid` and `test` by
  study, stratified by the rarest condition of a study, with the columns of `stratify_by` in `[split]` of the studies
  file; `StudySplit.apply` sets the `kind` of the measurements and `counts` reports each part; not the split of
  0.7.0, which stays in the `kind` column of the loader and is what the reproduction of the published fit uses; its tests are
  `tests/test_study_split.py`), `config.py` (`DataConfig`, `read_data_config`, `ConfigError`), `population.py` (sampling), `simulate.py` (batched panel,
  noise), `dataset.py` (`Panel`, split by patient into `train`, `valid` and `test`), `io.py` (the panel file and `HYBRIDODE_RUNS`; `reference_scale`: the spread of the population per observable from a reference sample of 5000 simulated patients, kept next to the dataset, the denominator of the normalized error and R2 in `diagnose` and `evaluate`;
  `dataset()` loads or generates it), `fitdata.py` (`FitData`: the data of a fit as points, curves, mappings and runs, with the role `kind` of a curve, from the
  panel with `from_panel` (truth known) or from the studies with `from_studies`; its tests are `tests/test_fitdata.py`),
  `studies.py` (`load_studies`: measurements of
  studies with the conditions of their treatment groups, from a local copy of the
  model repository which `HYBRIDODE_STUDIES` points at; never in this repository).
- `src/hybridode/setup/nn/simple_nn.py`: `SimpleNN`, built from `setup.mlp` and
  `setup.scaling`, for the two variants B and C with the same hidden layers: B
  (`b_simple_nn`; time, dose and covariates to the observables at that time) and C
  (`c_spline`; dose and covariates to the coefficients of `basis_functions` cubic B-splines
  per observable, knots equally spaced in `log1p(t / time_step)`; smooth, any time within
  the sampling times, an error outside). Outputs are scaled per observable in both. The
  network knows its variant (`output` property); the variant is chosen with `--variant` of
  `hybridode train` and `VARIANT` in the walk-through and is not part of the network file.
  The building blocks (networks, scaling, checkpoints) are in `src/hybridode/setup/`; change
  them there.
- `src/hybridode/setup/nn/neural_ode.py`: `NeuralODE` of variant D, the same `setup.mlp`
  as the right-hand side `do/dtau = f(o, x)` of the observables, solved with
  `setup.ode.integrate`. The field is autonomous: the time is never an input of a network
  (`time_input` was removed), so a dataset needs a monotone or a second independent state in the
  output vector for a single rise-and-fall output, and the absorption example has `Aelim`, the
  cumulative amount eliminated, for that. The ODE runs in a scaled time `tau` on standardized
  observables; the initial value (`setup/nn/initial.py`) is the mean of the training measurements at
  the first time and is not trained (a numpy array, so `fit` leaves it alone), except for an observable
  whose id is also an input column of the case (`Panel.initial_columns`, derived from the ids and never
  from the variant): there the start is that input, as for the two populations of Lotka-Volterra;
  `predict` takes any time from the first sampling time on.
- `src/hybridode/setup/nn/latent_ode.py`: `LatentODE` of variant E, two networks from the same
  `setup.mlp` on a latent state of `latent_size` components: the right-hand side
  `dz/dtau = f(z, x)` (autonomous) and a decoder to the standardized observables, and a trained
  start vector `z0`. The loss holds the decoded start at the initial value of D (`start_error`, weight
  `START_WEIGHT` in `tuning/objective.py`, not part of the selection loss `mse`). Only where an
  observable is an input column does an encoder from the scaled inputs replace `z0`, so that the
  start depends on the patient; `latent_inputs.png` exists only then. Scaled time, scaling and
  `predict` are those of `NeuralODE`. The networks get the `width` and `depth` of the network
  file, so the same file serves B, C, D and E; `latent_size` says what the state carries, not how
  large the networks are (for apixaban it changes the parameter count by 11 percent between 4 and
  16, because the hidden layers dominate). The last decoder layer starts at `DECODER_SCALE`
  (0.01) times its weights, so the first curves are flat. Not zero, which would make the
  prediction independent of the latent state and cut the gradient to the start and the
  right-hand side in the first step.
- `src/hybridode/setup/variants/`: the model of each trained variant and `build`, which dispatches
  on the variant (`setup.config.TRAINED`): `b_simple_nn.py` (`SimpleNNSurrogate`, B and C),
  `d_neural_ode.py` (`NeuralODESurrogate`) and `e_latent_ode.py` (`LatentODESurrogate`). The hybrid
  models come here. `tuning/train.py` runs the variants which solve an ODE on growing
  fractions of the sampling times (`horizons`, the time axis is cut), L-BFGS only on
  the last stage; `check_trained` turns `a_mechanistic` away, which is fitted.
- `src/hybridode/setup/runs.py`: the run directories
  `<data>/<network>/<variant>/<time>-<commit>` with `data.toml`,
  `network.toml` and `run.json` (`HYBRIDODE_RUNS` and the dataset files by hash are in
  `data/io.py`). `cli.py`: the command `hybridode`.
- Every walk-through is built along the six steps of `## The process` and uses their headings. What
  the notebooks share beyond that: `TUNING` names the round, a file of `configs/tuning/`, and `TRIALS`,
  `TIME_LIMIT`, `SEEDS` and `STEPS` in the cell tagged `parameters` set the budget of the tuning (the
  defaults are a quick demonstration, `STEPS = None` trains as long as the network file says); the notebook
  overrides the trials and the time of a trial only and prints the file, so no notebook has a search space of
  its own (`run_study`, `repeat`, `write_record`); the table of layer 1 and the checks of the structure are
  printed from `configs/evaluation/layer1.toml`; the tuning step ends with the learning curve over the share of training
  patients and the evaluation step with the structure checks and the solver and cost of the chosen
  setting; numbers on the training and validation patients are marked optimistic everywhere, because
  the setting is chosen on them. A new variant brings its walk-through in this layout.
- `notebooks/walkthrough_<variant id>.ipynb`, one per variant (`a_mechanistic`, `b_simple_nn`, `c_spline`,
  `d_neural_ode`, `e_latent_ode`), with the code (`inspect.getsource`) and the result of each step. Their
  parameter cells have the seven groups of the process, and the data and network default to `absorption` with
  `mlp_32x2_nll`. The notebooks are the only source of the documentation pages (`docs/walkthroughs.sh`
  executes them with their defaults); `tests/test_walkthrough.py` runs them, B to E for the pairs of
  `tests/conftest.py` (`WALKTHROUGHS`), and replaces only the assignments it names in the cell tagged
  `parameters`. Committed without outputs. A change of an interface a notebook uses updates the notebook, and a
  new variant gets its own notebook. What B and C share is explained in the notebook of B, which C refers to;
  C spells out the spline only.
- `walkthrough_d_neural_ode.ipynb`: the right-hand side, the untrained initial value, the solver and the
  training with growing horizons.
- `walkthrough_e_latent_ode.ipynb`: the two networks, the fixed initial value of the latent state and its
  residual, the small start of the decoder and the latent trajectory next to the decoded observables.
- `notebooks/walkthrough_lotka_volterra.ipynb`: the Lotka-Volterra bench, which runs several
  variants side by side in one notebook, each with its own study, and puts A beside them through the
  same `split_metrics`. The input of a trajectory is its initial values
  (`configs/data/lotka_volterra.toml`, the model `docs/content/examples/lotka_volterra.xml`), which is
  why this case is the one where the initial value of D and E may come from the input vector.
- `notebooks/walkthrough_a_mechanistic.ipynb`: variant A, the baseline. Its setup step shows what
  the model does before it is fitted (one patient, the states behind the observables, dose dependence,
  covariate scans, sensitivities with `jax.jacrev`, observables by inputs, time per simulated patient), which has no counterpart
  in the report of 0.7.0. Its tuning step is model fitting (multistart, traces, waterfall, cost per
  mapping, profiles, identifiability, Fisher information, and for Simulated Data the recovery of the
  true parameters) and then model validation. Its evaluation step writes the three tables and the
  figures of 0.7.0 with the classical PK/PD measures (a figure per mapping in `curves/` of the stage folder, the
  page shows the count) and puts the prediction of the authors beside ours. Every figure of the setup covers
  all observables. `FIT_STARTS` and `FIT_ITERATIONS` are its budget, `SCAN_POINTS`, `SCAN_DOSE_FACTOR` and `PROFILE_POINTS` its
  figures, `VALIDATION_RATIO` and `COMPARE_STRATEGIES` its model validation, `STUDY_SPLIT` (`published` or
  `by_study`) the division of Study Data and `OUT` the folder of the tables and figures (a temporary one if empty). Both sources run the same code; only the truth columns and the recovery exist for Simulated
  Data. Study Data needs the local copy of the measurements and a case with `[fit.parameters]`, so the
  test runs Simulated Data on absorption only, and the fit of the 24 parameters of apixaban is run by
  the user. Fitting and evaluation run per stage as the strategy of the data file says: `PK` and then `PD`
  (sequential, the second with the estimates of the first, for the studies as in the published fit and for
  Simulated Data by the `fit` of each observable) or one stage with every parameter (global).
- `notebooks/walkthrough_dataloading.ipynb`: step 3 of the process for Study Data, before any model
  is fitted: coverage per study and observable, the conditions of the treatment groups next to the
  ranges of the simulated panel, the time courses, data quality, the measurements against the
  predictions of the authors, and one group simulated with `sbml2jax`. It needs the local copy of the
  data, so its test skips where there is none.
- Tests write to a temporary `HYBRIDODE_RUNS` (autouse fixture in `tests/conftest.py`).

## Principles

- No substance-specific code: model files, species and parameter ids, doses,
  units and covariates live in configuration. A second, small test model runs
  through the same code in the tests to catch hidden assumptions.
- Simulations are compiled with `jax.jit` and batched with `jax.vmap` over
  subjects and doses; output times are concrete (see
  `docs/content/sbml2jax/simulation.md`).
- Fixed random seeds; every result is regenerated by a script in the
  repository.
- Generated files (datasets, weights, logs, figures of runs) are never
  committed; they go below `HYBRIDODE_RUNS`. Only figures of the documentation
  are committed, in `docs/content/images/`.
- Every hybrid model equals the mechanistic model at initialization (last
  network layer zero), checked by a test.
- Every comparison of variants uses the same split, the same training patients
  and the same measure list. A run with a reduced patient or study count is a
  demonstration, not a number to compare.
