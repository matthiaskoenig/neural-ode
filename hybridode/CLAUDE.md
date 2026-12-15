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
the plan. The long working version with the open decisions is
`local/thesis-docs/models.md`, which is not part of the repository.
Python >= 3.11 (3.11 for Colab; `.python-version` is 3.13, CI tests 3.13 and 3.14), packaged
with hatchling (version in `src/hybridode/__init__.py`), environment pinned by
`uv.lock`. Runtime dependencies: `sbml2jax`, `jax`, `numpy`, `equinox` (networks
and models as one pytree), `optax` (optimizers), `diffrax` (ODEs with a network
as the right-hand side).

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
uv run hybridode evaluate <run directory>                  # metrics and figures from saved weights
uv run python examples/simple_nn_surrogate.py configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml ../docs/content/images/simple-nn-surrogate-fits.png
```

## Structure

- `configs/`: a run is two TOML files, read by `src/hybridode/config.py`:
  `configs/data/` (`DataConfig`, `read_data_config`: SBML model, times, dose,
  covariates, observables with noise, population, seed; `times` is a list or
  `{ start, stop, step }`; the dataset hash
  depends on it only) and `configs/networks/` (`LearningConfig`,
  `read_learning_config`: `[network]` and `[training]`, with the options
  `loss` (`nll` default, `mse`), `weight_decay` (AdamW on the weight matrices,
  0 default), `basis_functions` of `grid_interpol` (12 default), `seed` (default the seed of the data),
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
- `src/hybridode/mlcore/`: the generic building blocks, the lower layer of the module.
  `mlp.py` (`mlp`, `ACTIVATIONS`), `scaling.py` (`Scaler`, numpy constants which are
  saved but not trained), `loss.py` (`gaussian_nll`, `ErrorModel`,
  `mean_squared_error`), `fit.py` (`FitSettings`, `fit`, `is_trainable`),
  `checkpoint.py` (`save_weights`, `load_weights`), `ode.py` (`integrate`: solves
  `dy/dt = field(t, y, args)` with diffrax `Tsit5` and an adaptive step size,
  differentiable and traceable, so a network can be the right-hand side; the only
  place of the module which knows diffrax). Nothing here knows a mechanistic model,
  a substance or a panel of patients, and nothing here imports from the rest of
  `hybridode`; `src/hybridode/mlcore/.ruff.toml` enforces that with `TID251`. Its tests
  are `tests/test_mlcore_nn.py`, `test_mlcore_ode.py` and `test_mlcore_training.py`, small
  regression problems which need neither a model nor a network connection.
- `src/hybridode/data/`: `population.py` (sampling), `simulate.py` (batched panel,
  noise), `dataset.py` (`Panel`, split by patient), `io.py` (the panel file;
  `dataset()` loads or generates it), `studies.py` (`load_studies`: measurements of
  studies with the conditions of their treatment groups, from a local copy of the
  model repository which `HYBRIDODE_STUDIES` points at; never in this repository).
- `src/hybridode/nn/simple_nn.py`: `SimpleNN`, built from `mlcore.mlp` and
  `mlcore.scaling`, with three output forms (`config.OUTPUT_FORMS`) and the same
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
  (runs without it are `pointwise`). The generic parts (networks, scaling, losses, `fit`,
  checkpoints) are in `src/hybridode/mlcore/`; change them there.
- `src/hybridode/nn/neural_ode.py`: `NeuralODE` of variant B1, the same `mlcore.mlp`
  as the right-hand side `do/dt = f(o, x)` of the observables, solved with
  `mlcore.ode.integrate`. The ODE runs in a
  scaled time `tau` on standardized observables; the initial value is the mean of the
  training measurements at the first time and is not trained (a numpy array, so `fit`
  leaves it alone); `predict` takes any time from the first sampling time on.
- `src/hybridode/nn/latent_ode.py`: `LatentODE` of variant B2, three networks from the same
  `mlcore.mlp` on a latent state of `latent_size` components: an encoder for its initial
  value from the inputs of the patient, the right-hand side `dz/dtau = f(z, x, tau)`, and a
  decoder to the standardized observables. Scaled time, scaling and `predict` are those of
  `NeuralODE`. All three networks get the `width` and `depth` of the network file, so the
  same file serves A, B1 and B2; `latent_size` says what the state carries, not how large
  the networks are (for apixaban it changes the parameter count by 11 percent between 4 and
  16, because the hidden layers dominate). The last decoder layer starts at `DECODER_SCALE`
  (0.01) times its weights, so the first curves are flat. Not zero, which would make the
  prediction independent of the latent state and cut the gradient to the encoder and the
  right-hand side in the first step.
- `src/hybridode/training/`: `train.py` (a run), `load.py` (the model of a run),
  `loss.py`, `seeds.py`.
- `src/hybridode/evaluation/`: `evaluate.py` (metrics and figures of a run),
  `metrics.py`, `plots.py`.
- `src/hybridode/variants/`: the model of each variant and `build`, which dispatches
  on the variant (`config.VARIANTS`): `simple_nn_surrogate.py` (`SimpleNNSurrogate`),
  `neural_ode_surrogate.py` (`NeuralODESurrogate`) and `latent_ode_surrogate.py`
  (`LatentODESurrogate`). The hybrid models come here.
  The variant is a switch like the output form: `--variant` of `hybridode train`,
  `VARIANT` in the walk-through, `variant` in `run.json` (runs without it are
  `simple_nn`). `training/train.py` runs the variants which solve an ODE on growing
  fractions of the sampling times (`horizons`, the time axis is cut), L-BFGS only on
  the last stage.
- `src/hybridode/runs.py`: `HYBRIDODE_RUNS`, dataset files by hash, run directories
  `<data>/<network>/<output form or variant>/<time>-<commit>` with `data.toml`,
  `network.toml` and `run.json`. `cli.py`: the command `hybridode`.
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
- `notebooks/walkthrough_mechanistic_ode.ipynb`: the mechanistic model as the baseline
  (`DATA`, `OBSERVABLE`, `STUDY_LIMIT`, `SCAN_POINTS`): one patient, the states behind the
  observables, the treatment groups of the studies against their measurements, dose dependence,
  covariate scans, sensitivities with `jax.grad`, and the time per simulated patient as the
  reference of the speed comparison. Its section on the studies skips itself where the local
  copy of the data is missing, the rest runs anyway.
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
