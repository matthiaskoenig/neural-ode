# Contributing

The repository is [matthiaskoenig/neural-ode](https://github.com/matthiaskoenig/neural-ode). Changes go through pull requests against `main`.

## Layout

The repository is a monorepo. Every top-level directory is a module: a self-contained Python package with its own `pyproject.toml`, `uv.lock`, `tests/`, `CLAUDE.md` and a CI workflow `.github/workflows/<module>.yml`, which runs with `working-directory: <module>` and only on changes under it. Run the commands of a module from its directory. New modules (hybrid models, PEtab SciML export) go into new top-level directories and depend on `sbml2jax` as a package, not by importing its files.

```text
.
├── sbml2jax/            # work package 1, see sbml2jax/CLAUDE.md
├── hybridode/              # work package 2, see hybridode/CLAUDE.md
├── docs/                # this documentation, see below
│   ├── content/         # the pages
│   ├── zensical.toml    # configuration of the site
│   └── pyproject.toml   # the tools which build the site (not a package)
└── .pre-commit-config.yaml
```

## Checks of sbml2jax

```bash
cd sbml2jax
uv sync --extra dev
uv run pre-commit install

uv run pytest                                  # unit tests and the pinned models against roadrunner
tox r -e ruff                                  # lint and format check
SBML2JAX_TESTSUITE=1 tox r -e testsuite        # no regressions against testsuite/results.json
```

Code style: [ruff](https://docs.astral.sh/ruff/) with the `.ruff.toml` of the module, Google style docstrings on modules, classes and functions; they are the [API reference](api/index.md).

### Tests of sbml2jax

| file | checks |
| --- | --- |
| `tests/test_architecture.py` | the five packages in one direction (`data/`, then `setup/`, then `tuning/` and `evaluation/` which never import each other, then `reporting/` on top), the layers inside `setup/`, and that `tuning/`, `evaluation/` and `reporting/` never name a variant but ask the registry; the package imports and double precision is enabled through `sbml2jax` |
| `tests/test_config.py` | the data and network files of `configs/` are read; a wrong or missing value is a `ConfigError`; the hash of a dataset changes with the data settings only; the options of the training and their defaults (`loss`, `weight_decay`, `seed`, `warmup`, `select`, `noise`, weights, `output_scale`) |
| `tests/test_data.py`, `tests/test_fitdata.py`, `tests/test_lotka_volterra.py` | sampled patients are within their bounds and reproducible; the batched synthetic data equal the simulation of each patient on its own; ids are checked against the model; noise, split by patient, saving and loading; the data of a fit from the patients of synthetic data and from the studies; the Lotka-Volterra bench through `sbml2jax` against the ODE solved by scipy |
| `tests/test_studies.py`, `tests/test_study_split.py`, `tests/test_apixaban.py` | the clinical study data: the join of measurements and groups on a small made-up data set, the split by study stratified by condition, and the ids of `configs/apixaban.toml` in the pinned apixaban model (downloads the model once) |
| `tests/test_setup_blocks.py`, `tests/test_setup_ode.py`, `tests/test_setup_io.py` | the building blocks of `src/hybridode/setup/`: the multilayer perceptron and the scaling, the solver `integrate` on problems with a known solution and its gradient, the folders of a run, loading it back and the command line |
| `tests/test_variants_bc.py`, `tests/test_neural_ode.py`, `tests/test_latent_ode.py`, `tests/test_variant_a.py`, `tests/test_initial_value.py` | the variants on the small test model: the base of the predictors and the variants B and C, the NeuralODE-Proxy and the LatentODE-Proxy (the variant switch, the solver, runs and files), variant A as a variant of the registry, and the initial value of a trajectory, which `SyntheticData` decides and never the variant |
| `tests/test_tuning_fit.py` | the losses, the optimization, the saved weights, the diagnosis of a run and the learning figure on small regression problems; none of them needs a model |
| `tests/test_tuning_space.py`, `tests/test_tuning_study.py`, `tests/test_tuning_rounds.py` | the tuning layer: the roles of a study and the Sobol sampler (reproducible, a larger budget extends a smaller one, the sections of `configs/tuning.toml` are read); studies of the variants B, D and E with a few trials (the files of each trial, the failures by class counted while the study goes on, solver steps and self-consistency, repetition over seeds, the figures and the launch record); a round and the setting it hands on (the lowest selection loss, in a numerics round the consistent setting with the fewest solver steps), the chain of rounds and the learning curve |
| `tests/test_fitting.py`, `tests/test_strategy.py`, `tests/test_fit_run.py` | the fit of variant A: the objective, the multistart, the profiles, the Fisher information and the recovery of the parameters, the stages of a fit, the fit strategies and the model validation which decides on them, and the run on Lotka-Volterra |
| `tests/test_metrics.py`, `tests/test_evaluation.py`, `tests/test_fit_metrics.py` | the error formulas (RMSE, MAE, fold errors, coverage, skill) against hand-computed values; AUC, Cmax and tmax, the error model recovered from known noise, AIC and BIC from their formulas, the summary over seeds, the evaluation of a run and of variant A; the measures of the goodness of fit against the apixaban fit and the curve figures |
| `tests/test_solver_checks.py`, `tests/test_surrogates.py`, `tests/test_extrapolation.py`, `tests/test_uncertainty.py`, `tests/test_figures.py` | the add-ons of the model class: counted evaluations of the right-hand side, the change at a tenth of the tolerances and the swap of the solver; the mass balance, the violations and the speed of a proxy; the error beyond the sampling window; predictive intervals and their scores; the figures of where and how a model is wrong |
| `tests/test_reporting.py` | the Single-Variant Report of a variant and the Cross-Variant Comparison: every report is a folder named by time, variant and system and is never overwritten, `report.md` and `report.json` hold the tuning and the evaluation, the figures lie in that folder, are linked and stand under the heading of their evaluation family, and `report.pdf` is written where a browser can print it, several reports are combined into one, a demonstration never enters a comparison, the reports folder of the module is ignored by git |
| `tests/test_walkthrough.py` | `notebooks/walkthrough_<variant>.ipynb` runs from the first to the last cell: the notebooks of variants A to E (B for `absorption` and `apixaban`, the others for `absorption`; the apixaban model is downloaded once) and the comparison notebook, which runs every variant on one system (for `lotka_volterra` and `absorption`), the notebook of the clinical study data where a local copy of the study data exists, and all of them are committed without outputs; they follow the six steps configuration, model setup, model data, model tuning, model evaluation and report (for the mechanistic one the tuning is model fitting and model validation) and run with a tiny budget of every round of the tuning (two trials, a few steps) |

All tests but `test_apixaban.py` and the apixaban cases of `test_walkthrough.py` run without a network connection on `docs/content/examples/absorption.xml`, with the generated files in a temporary directory.

## Documentation

The documentation lives in `docs/`: the pages in `docs/content/`, the configuration `docs/zensical.toml` and the tools in `docs/pyproject.toml` with their `uv.lock`. It is built with [zensical](https://zensical.org); the API reference is rendered from the docstrings by [mkdocstrings](https://mkdocstrings.github.io/python/), which reads the sources statically. From `docs/`:

```bash
uv sync                              # zensical and mkdocstrings
uv run zensical serve                # live preview on http://localhost:8000
sh walkthroughs.sh                   # the walk-through pages, from the notebooks of the modules
uv run zensical build --strict       # the site in docs/site/, a broken link fails
```

## Walk-throughs

Every module has a walk-through: a notebook in `<module>/notebooks/` which follows an example from the input to the output, step by step, with the code and the result of each step. The example is chosen in its cell tagged `parameters`: a model of `sbml2jax/examples/models/models.toml` or the id of an SBML test suite case, or a case of `hybridode/configs/`; nothing in the notebook is specific to it, and the tests run it for every model or case. It is the only source of the walk-through page of its module. `docs/walkthroughs.sh` executes it with its default (the small absorption model) in the environment of the module and writes it as a page with its figures (`docs/content/sbml2jax/walkthrough.md`, `docs/content/models/walkthrough-b-simple-nn.md`); the pages are generated and not committed. The test `tests/test_walkthrough.py` of the module runs the notebook, so a change of the code which breaks it fails the checks of the module.

| notebook | page |
| --- | --- |
| `sbml2jax/notebooks/walkthrough.ipynb` | [Walk-through](sbml2jax/walkthrough.md) |
| `hybridode/notebooks/walkthrough_a_mechanistic.ipynb` | [Walk-through of the mechanistic model](models/walkthrough-a-mechanistic.md) |
| `hybridode/notebooks/walkthrough_b_simple_nn.ipynb` | [Walk-through of the SimpleNN-Proxy](models/walkthrough-b-simple-nn.md) |
| `hybridode/notebooks/walkthrough_c_spline.ipynb` | [Walk-through of the Spline-Proxy](models/walkthrough-c-spline.md) |
| `hybridode/notebooks/walkthrough_d_neural_ode.ipynb` | [Walk-through of the NeuralODE-Proxy](models/walkthrough-d-neural-ode.md) |
| `hybridode/notebooks/walkthrough_e_latent_ode.ipynb` | [Walk-through of the LatentODE-Proxy](models/walkthrough-e-latent-ode.md) |
| `hybridode/notebooks/walkthrough_model_comparison.ipynb` | [Walk-through of the model comparison](models/walkthrough-model-comparison.md) |

Notebooks are committed without outputs. `hybridode/notebooks/walkthrough_a_studydataexploration.ipynb`, the exploration of the clinical study data of variant A, is no page: it needs a local copy of the study data. A later hybrid variant gets its own notebook, `walkthrough_<variant>.ipynb`, and a line in `docs/walkthroughs.sh`.

Some pages show files of the repository, included with `--8<--` (pymdownx.snippets), so they cannot go out of date:

| page | included file | regenerated by |
| --- | --- | --- |
| [SBML test suite](sbml2jax/testsuite.md) | `sbml2jax/docs/testsuite.md` | `sbml2jax-testsuite run` or `report` |
| [Conversion issues](sbml2jax/conversion-issues.md) | `sbml2jax/docs/conversion-issues.md` | edited by hand |
| [Home](index.md#a-first-simulation) | `sbml2jax/examples/first_simulation.py`, figure `docs/content/images/first-simulation.png` | `uv run python examples/first_simulation.py ../docs/content/images/first-simulation.png` in `sbml2jax/` |
| [Generated module](sbml2jax/generated-module.md) | `docs/content/examples/absorption.py` | `uv run sbml2jax ../docs/content/examples/absorption.xml -o ../docs/content/examples/absorption.py` in `sbml2jax/` |
| [Pinned models](sbml2jax/models.md) | `sbml2jax/examples/models/models.toml`, `sbml2jax/examples/verify_model.py` | edited by hand |

The workflow `.github/workflows/docs.yml` regenerates `docs/content/examples/absorption.py` and fails if it differs from the committed file, executes the walk-throughs, builds the site with `--strict` on every pull request, and publishes it to GitHub Pages on every push to `main`. The site is https://matthiaskoenig.github.io/neural-ode/; GitHub Pages is enabled in the settings of the repository (Pages, source "GitHub Actions").
