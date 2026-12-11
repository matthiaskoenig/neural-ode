# CLAUDE.md

This file provides guidance when working with code in this repository.

## Project

`hybridode` puts neural networks into mechanistic PK/PD models: work package 2 of
the M.Sc. thesis "Hybrid neural-network ODE models for PK/PD" (supervisor
Matthias König). The mechanistic model comes from `sbml2jax`, imported as a
package; this module adds data generation, networks and training. The plan of
the three variants (A covariate model, B effect model, C absorption UDE) and
the SimpleNN-Surrogate with plain networks is in `docs/content/hybrid/index.md` and
`docs/content/roadmap.md` at the repository root.
Python >= 3.11 (3.11 for Colab; `.python-version` is 3.13, CI tests 3.13 and 3.14), packaged
with hatchling (version in `src/hybridode/__init__.py`), environment pinned by
`uv.lock`. Runtime dependencies: `sbml2jax`, `mlcore` (networks, losses, optimization),
`jax`, `numpy`, `equinox` (networks and models as one pytree).

## Repository

`hybridode` is a module of the monorepo `matthiaskoenig/neural-ode`; this
directory is a self-contained package (own `pyproject.toml`, `uv.lock`,
tests). `sbml2jax` and `mlcore` are path dependencies on `../sbml2jax` and `../mlcore` (`[tool.uv.sources]`);
never import files of it directly. Run all commands below from `hybridode/`. CI:
`.github/workflows/hybridode.yml` at the repository root
(`working-directory: hybridode`, runs on changes under `hybridode/`, `sbml2jax/` or `mlcore/`);
pre-commit: `.pre-commit-config.yaml` at the root.

## Commands

```bash
uv sync --extra dev
uv run pre-commit install

uv run pytest          # unit tests (-n 4 with pytest-xdist)
tox r -e ruff          # lint and format check

uv run hybridode generate configs/data/absorption.toml                      # simulate the panel of the data
uv run hybridode train configs/data/apixaban.toml configs/networks/mlp.toml # generate if missing, train, evaluate
uv run hybridode evaluate <run directory>                  # metrics and figures from saved weights
uv run python examples/simple_nn_surrogate.py configs/data/apixaban.toml configs/networks/mlp.toml ../docs/content/images/simple-nn-surrogate-fits.png
```

## Structure

- `configs/`: a run is two TOML files, read by `src/hybridode/config.py`:
  `configs/data/` (`DataConfig`, `read_data_config`: SBML model, times, dose,
  covariates, observables with noise, population, seed; `times` is a list or
  `{ start, stop, step }`; the dataset hash
  depends on it only) and `configs/networks/` (`LearningConfig`,
  `read_learning_config`: `[network]` and `[training]`, with the options
  `loss` (`nll` default, `mse`), `weight_decay` (AdamW on the weight matrices,
  0 default), `basis_functions` of `grid_interpol` (12 default) and `seed` (default the seed of the data)).
  `data/absorption.toml` with `networks/mlp_small.toml` is the small test
  model (`docs/content/examples/absorption.xml`); `data/apixaban.toml`
  with `networks/mlp.toml` the SimpleNN-Surrogate of the documentation.
- `src/hybridode/data/`: `population.py` (sampling), `simulate.py` (batched panel,
  noise), `dataset.py` (`Panel`, split by patient), `io.py` (the panel file;
  `dataset()` loads or generates it).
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
  checkpoints) are in the module `mlcore`; change them there.
- `src/hybridode/training/`: `train.py` (a run), `load.py` (the model of a run),
  `loss.py`, `seeds.py`.
- `src/hybridode/evaluation/`: `evaluate.py` (metrics and figures of a run),
  `metrics.py`, `plots.py`.
- `src/hybridode/variants/`: the model of each variant; `simple_nn_surrogate.py`
  (`SimpleNNSurrogate`, `build`). The hybrid models A, B and C come here.
- `src/hybridode/runs.py`: `HYBRIDODE_RUNS`, dataset files by hash, run directories
  `<data>/<network>/<output>/<time>-<commit>` with `data.toml`, `network.toml`
  and `run.json`. `cli.py`: the command `hybridode`.
- `notebooks/walkthrough_simple_nn_surrogate.ipynb`: the SimpleNN-Surrogate of one run (`DATA` and
  `NETWORK` and `OUTPUT` in its cell tagged `parameters`, default `absorption`
  with `mlp_small`, `pointwise`) step by step, with the code (`inspect.getsource`) and the result
  of each step. Nothing in it is specific to the data. It is the only source of
  the documentation page (`docs/walkthroughs.sh` executes it with the default);
  `tests/test_walkthrough.py` runs it for the pairs of `tests/conftest.py`
  (`WALKTHROUGHS`: both pairs `pointwise`, the small one also `grid` and `grid_interpol`). Committed without outputs.
  A change of an interface it uses updates the notebook. A later variant gets
  its own `walkthrough_<variant>.ipynb`.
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
