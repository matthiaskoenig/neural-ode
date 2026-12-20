# CLAUDE.md

This file provides guidance when working with code in this repository.

## Project

`hybridode` puts neural networks into mechanistic PK/PD models: work package 2 of
the M.Sc. thesis "Hybrid neural-network ODE models for PK/PD" (supervisor
Matthias König). The mechanistic model comes from `sbml2jax`, imported as a
package; this module adds data generation, networks and training. The five
variants (A SimpleNN-Surrogate, B1 NeuralODE-Surrogate, B2 LatentODE-Surrogate,
C pharmacodynamics, D parts of the ODE system, E coupled networks) are described
in `docs/content/models/` at the repository root, one page per model, with
`docs/content/models/index.md` as the overview and `docs/content/roadmap.md` as
the plan. The long working version with the open decisions is kept outside the
repository.
Python >= 3.11 (3.11 for Colab; `.python-version` is 3.13, CI tests 3.13 and 3.14), packaged
with hatchling (version in `src/hybridode/__init__.py`), environment pinned by
`uv.lock`. Runtime dependencies: `sbml2jax`, `jax`, `numpy`, `equinox` (networks
and models as one pytree), `optax` (optimizers), `diffrax` (ODEs with a network
as the right-hand side), `scipy` (the Sobol sampler of the search space of a study).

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
  covariates, observables with noise, population, seed; `times` is a list or
  `{ start, stop, step }`; an observable with `cumulative = true` is an amount which cannot
  decrease, which only the structure check reads and the dataset hash ignores; the dataset hash
  depends on the rest only) and `configs/networks/` (`LearningConfig`,
  `read_learning_config`: `[network]` and `[training]`, with the options
  `loss` (`nll` default, `mse`, `mse_log`), `weight_decay` (AdamW on the weight matrices,
  0 default), the knobs of the tuning `warmup` (fraction of the Adam steps with a rising
  learning rate, 0 default), `select` (`objective` default or `mse`: what chooses the checkpoint
  on the validation patients), `noise` (`free` default or `fixed`: the error model is the noise
  of the data and not trained), `[training.weights]` (weight of an observable in the loss by
  name) and `output_scale` in `[network]` (factor on the last layer at initialization; without it
  each variant keeps its own start), `basis_functions` of `grid_interpol` (12 default), `seed` (default the seed of the data),
  and for the variants which solve an ODE `time_input`, `rtol`, `atol`, `max_steps`
  and `latent_size` of B2 (8 default) in `[network]` and `horizons` in `[training]`).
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
- The source is the data and the three parts of a model, and the parts import in one
  direction only: `data/` knows nothing of the rest, `setup/` imports `data/`, and
  `tuning/` and `evaluation/` import `setup/` and `data/` but not each other, `mechanistic/` imports `data/` and
  `shared/` only, and `reporting/` imports all of them and is imported by none. What both
  need lives in `src/hybridode/shared/`, which imports at most `data/`: `metrics.py` (`rmse`,
  `nrmse`, `r2` and `panel_metrics`, which names the part of the split it was computed on)
  and `plotting.py` (colors, style, saving), and the measures and figures of the fit of the data of a `FitData`,
  `fit_metrics.py` (`residuals`, `objective`, `fit_tables`: the three tables of 0.7.0 per kind, observable and mapping, with
  the weights, `RMSE_w`, AIC and BIC, `GMFE` and `AFE` named as in 0.7.0, which is the opposite of `fold_errors`, and the truth
  columns for simulated data) and `fit_plots.py` (goodness of fit, Bland-Altman, residual boxplot, time courses). Only what
  several parts use goes there. Their tests are `tests/test_fit_metrics.py`.
  - `src/hybridode/setup/`: what a model is made of, `config.py` (`LearningConfig`,
    `read_learning_config`, `VARIANTS`, `OUTPUT_FORMS`), `mlp.py` (`mlp`, `ACTIVATIONS`),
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
    and the fixed ones, named like the keys of a network file; `sample`: a scrambled Sobol
    sequence, the same trials for the same seed and a budget which only extends them),
    `study.py` (`run_study`: one run per trial in `<runs>/<data>/<network>/studies/<variant>/<study>-<time>/trial-NNN`
    with `study.json`; a trial which fails is classified, `nan`, `step_limit` or `timeout`, and
    counted, any other error is raised; the time limit is checked at the evaluations of the
    training, a step is never interrupted; a trial starts from the text of the network file, which
    `setup.config.override_learning_config` changes), `numerics.py` (solver steps and the
    self-consistency at a tenth of the tolerances of a trained B1 or B2, recorded in every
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
    `residual_boxplot.png`, `curves.png`, `test_fits.png` and `curve_parity.png`; `split_metrics` is the one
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
  start, `log`, `stage`). Its tests are `tests/test_mechanistic.py` (absorption, a fit of three parameters) and
  `tests/test_stages.py`.
- `src/hybridode/data/`: `config.py` (`DataConfig`, `read_data_config`, `ConfigError`), `population.py` (sampling), `simulate.py` (batched panel,
  noise), `dataset.py` (`Panel`, split by patient into `train`, `valid` and `test`), `io.py` (the panel file and `HYBRIDODE_RUNS`; `reference_scale`: the spread of the population per observable from a reference sample of 5000 simulated patients, kept next to the dataset, the denominator of the normalized error and R2 in `diagnose` and `evaluate`;
  `dataset()` loads or generates it), `fitdata.py` (`FitData`: the data of a fit as points, curves, mappings and runs, with the role `kind` of a curve, from the
  panel with `from_panel` (truth known) or from the studies with `from_studies`; its tests are `tests/test_fitdata.py`),
  `studies.py` (`load_studies`: measurements of
  studies with the conditions of their treatment groups, from a local copy of the
  model repository which `HYBRIDODE_STUDIES` points at; never in this repository).
- `src/hybridode/setup/nn/simple_nn.py`: `SimpleNN`, built from `setup.mlp` and
  `setup.scaling`, with three output forms (`setup.config.OUTPUT_FORMS`) and the same
  hidden layers: `pointwise` (default; time, dose and covariates to the
  observables at that time) and `grid` (dose and covariates to the observables
  at all sampling times of the data; `predict` raises for other times, also
  under `jax.jit`; between the times nothing is predicted, figures mark the
  values and join them linearly) and `grid_interpol` (dose and covariates to the
  coefficients of `basis_functions` cubic B-splines per observable, knots equally
  spaced in `log1p(t / time_step)`; smooth, any time within the sampling times,
  an error outside). Outputs are scaled per observable in all forms.
  The form is a switch, not part of the network file: `--output` of
  `hybridode train`, `OUTPUT` in the walk-through, `output` in `run.json`
  (runs without it are `pointwise`). The building blocks (networks, scaling,
  checkpoints) are in `src/hybridode/setup/`; change them there.
- `src/hybridode/setup/nn/neural_ode.py`: `NeuralODE` of variant B1, the same `setup.mlp`
  as the right-hand side `do/dt = f(o, x)` of the observables, solved with
  `setup.ode.integrate`. The ODE runs in a
  scaled time `tau` on standardized observables; the initial value is the mean of the
  training measurements at the first time and is not trained (a numpy array, so `fit`
  leaves it alone); `predict` takes any time from the first sampling time on.
- `src/hybridode/setup/nn/latent_ode.py`: `LatentODE` of variant B2, three networks from the same
  `setup.mlp` on a latent state of `latent_size` components: an encoder for its initial
  value from the inputs of the patient, the right-hand side `dz/dtau = f(z, x, tau)`, and a
  decoder to the standardized observables. Scaled time, scaling and `predict` are those of
  `NeuralODE`. All three networks get the `width` and `depth` of the network file, so the
  same file serves A, B1 and B2; `latent_size` says what the state carries, not how large
  the networks are (for apixaban it changes the parameter count by 11 percent between 4 and
  16, because the hidden layers dominate). The last decoder layer starts at `DECODER_SCALE`
  (0.01) times its weights, so the first curves are flat. Not zero, which would make the
  prediction independent of the latent state and cut the gradient to the encoder and the
  right-hand side in the first step.
- `src/hybridode/setup/variants/`: the model of each variant and `build`, which dispatches
  on the variant (`setup.config.VARIANTS`): `simple_nn_surrogate.py` (`SimpleNNSurrogate`),
  `neural_ode_surrogate.py` (`NeuralODESurrogate`) and `latent_ode_surrogate.py`
  (`LatentODESurrogate`). The hybrid models come here.
  The variant is a switch like the output form: `--variant` of `hybridode train`,
  `VARIANT` in the walk-through, `variant` in `run.json` (runs without it are
  `simple_nn`). `tuning/train.py` runs the variants which solve an ODE on growing
  fractions of the sampling times (`horizons`, the time axis is cut), L-BFGS only on
  the last stage.
- `src/hybridode/setup/runs.py`: the run directories
  `<data>/<network>/<output form or variant>/<time>-<commit>` with `data.toml`,
  `network.toml` and `run.json` (`HYBRIDODE_RUNS` and the dataset files by hash are in
  `data/io.py`). `cli.py`: the command `hybridode`.
- The walk-throughs of the variants have the four parts of a model, as `## Model setup`, `## Model data`,
  `## Model tuning` and `## Model evaluation`: the configuration and the network; the data; the building
  blocks of a training run with its diagnosis on the validation patients, then a study (a visible TOML
  cell, `run_study`, `repeat`, `write_record`) which chooses the setting; and the chosen setting trained
  with fresh seeds, `evaluate` on the test patients and `summarize`. `TRIALS`, `TIME_LIMIT`, `SEEDS` and
  `STEPS` in the cell tagged `parameters` set the budget of the tuning (the defaults are a quick
  demonstration, `STEPS = None` trains as long as the network file says). The tuning part ends with
  the learning curve over the share of training patients, the evaluation part with the structure
  checks and the solver and cost of the chosen setting, and a last section `## Report` writes the
  summary report of the variant; the numbers on the training and validation
  patients are marked optimistic everywhere, because the setting is chosen on them. A new variant brings its
  walk-through in this layout.
- `notebooks/walkthrough_simple_nn_surrogate.ipynb`: the SimpleNN-Surrogate of one run (`DATA` and
  `NETWORK` and `OUTPUT` in its cell tagged `parameters`, default `absorption`
  with `mlp_32x2_nll`, `pointwise`) step by step, with the code (`inspect.getsource`) and the result
  of each step. Nothing in it is specific to the data. It is the only source of
  the documentation page (`docs/walkthroughs.sh` executes it with the default);
  `tests/test_walkthrough.py` runs it for the pairs of `tests/conftest.py`
  (`WALKTHROUGHS`: both pairs `pointwise`, the small one also `grid` and `grid_interpol`). Committed without outputs.
  A change of an interface it uses updates the notebook. A later variant gets
  its own `walkthrough_<variant>.ipynb`.
- `notebooks/walkthrough_neural_ode_surrogate.ipynb`: the same for variant B1
  (`DATA`, `NETWORK`, `VARIANT`, default `absorption` with `mlp_32x2_nll`), with the
  right-hand side, the initial value, the solver and the training with growing
  horizons.
- `notebooks/walkthrough_latent_ode_surrogate.ipynb`: the same for variant B2
  (`DATA`, `NETWORK`, `VARIANT`, default `absorption` with
  `mlp_32x2_nll`), with the three networks, the learned initial value of the latent
  state, the small start of the decoder, the latent trajectory next to the decoded
  observables, and the training with growing horizons.
- `notebooks/walkthrough_lotka_volterra.ipynb`: the Lotka-Volterra bench (`DATA`, `NETWORK`, `TRIALS`,
  `TIME_LIMIT`, `SEEDS`, `STEPS`) in the four parts of a model: setup, data, tuning (a study of each of A in its
  three output forms, B1 and B2 from a visible TOML cell, the best trial repeated over seeds) and evaluation (the chosen setting
  trained with fresh seeds, `evaluate` and `summarize`, the mechanistic model through the same
  `split_metrics`). The input of a trajectory is its initial values (`configs/data/lotka_volterra.toml`,
  the model `docs/content/examples/lotka_volterra.xml`). The mechanistic model is the comparison. The defaults are a quick demonstration;
  `STEPS = None` and more trials and seeds are the real run.
- `notebooks/walkthrough_mechanistic_ode.ipynb`: the mechanistic model as the baseline (`DATA`, `OBSERVABLE`, `SOURCE`,
  `STUDY_LIMIT`, `SCAN_POINTS`, `PATIENTS`, `FIT_STARTS`, `FIT_ITERATIONS`, `PROFILE_POINTS`, `CURVES`). The model is 0.7.0
  with its given parameters, nothing is trained or tuned, so the parts are setup (one patient, states, dose dependence,
  covariate scans, sensitivities with `jax.grad`, time per simulated patient), data (the panel, and the `FitData` of
  `SOURCE`: `simulated`, the virtual patients with known truth, or `studies`, the published measurements), fitting (multistart,
  traces, waterfall, cost per mapping, profiles, identifiability, Fisher information, and for simulated data the recovery of
  the true parameters) and evaluation (the three tables and four figures of 0.7.0 with the classical PK/PD measures, per study
  for measurements, and the prediction of the authors beside ours). Both sources run the same
  code, only the truth columns and the recovery exist for simulated data. `SOURCE = "studies"` needs the local copy of the
  data and a case with `[fit.parameters]`, so the test runs `simulated` on absorption only; the fit of the 24 parameters of
  apixaban is run by the user. Fitting and evaluation run per stage: one stage with all parameters for simulated data, `PK`
  and then `PD` for the studies as in the published fit (the second with the estimates of the first), with a check against
  the published prediction before the fit and the estimates beside those of 0.7.0 after it.
- `notebooks/walkthrough_dataloading.ipynb`: the study data of `configs/studies/` before any
  model is fitted (`CASE`, `OBSERVABLE`): coverage per study and observable, the
  conditions of the treatment groups next to the ranges of the simulated panel, the
  time courses, data quality, the measurements against the predictions of the
  authors, and one group simulated with `sbml2jax`. It needs the local copy of the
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
