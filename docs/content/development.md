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
| `tests/test_jaxmath.py` | translation of SBML formulas to `jnp` expressions: values of the operators and functions, real powers of a negative base and their finite gradients, collected dependencies, local names, errors for `delay` and `rateOf` |
| `tests/test_variables.py` | Python names of SBML ids: ids kept where possible, reserved words and keywords renamed, derived names unique |
| `tests/test_codegen.py` | assignments ordered by their dependencies; cyclic and missing definitions raise |
| `tests/test_pinned.py` | pinned models, without network (a local directory as remote, the absorption model): download into the cache, use of the cache, a wrong checksum raises and caches nothing, a damaged cache is downloaded again, a branch warns and follows the remote, a local model is returned as it is, invalid definitions and models files raise |
| `tests/test_models.py` | milestone of work package 1, for every model of `examples/models/models.toml` (absorption, apixaban, glimepiride, dapagliflozin; the published ones need network on the first run, then the cache): all outputs match roadrunner (oral dose, 24 h, 97 time points), the gradient of the plasma concentration matches finite differences |
| `tests/test_jit.py` | on the absorption model, without network: `simulate` under `jax.jit` and `jax.vmap` equals the eager simulation (subjects with different clearance and dose), the gradient under `jax.jit` equals the eager gradient, the function is traced once for different values, also for other output times, which may be traced and batched; decreasing output times raise |
| `tests/test_events.py` | on small models which the test writes, without network: events at a time and at a state, delays, values from the trigger time or the execution, persistence, priorities, initial values of triggers, events with segments, `jax.jit` and `jax.vmap` with events, the gradient through an event time in reverse and forward mode against central differences; a rate rule of a stoichiometry, the defaults of libroadrunner, a level 2 model, a sum of 3000 terms, unsupported triggers, the `Chord` root finder |
| `tests/test_walkthrough.py` | `notebooks/walkthrough.ipynb` runs from the first to the last cell for every model of `examples/models/models.toml` and for the test suite cases 00001 and 01124, `notebooks/walkthrough_testsuite.ipynb` for these two cases into a temporary directory (the published models and the suite need network on the first run); the notebooks are committed without outputs |
| `tests/test_testsuite_full.py` | gate, only with `SBML2JAX_TESTSUITE=1`: no regression against the committed results of the SBML test suite in `testsuite/results.json` |

The tests which need no network are `test_jaxmath.py`, `test_variables.py`, `test_codegen.py`, `test_pinned.py`, `test_jit.py`, `test_events.py` and the absorption model of `test_models.py` and `test_walkthrough.py`; their model is `docs/content/examples/absorption.xml`. `test_models.py` downloads the pinned models once into `~/.cache/sbml2jax/models/` (or `SBML2JAX_CACHE`), the test suite gate downloads the SBML test suite into the same cache. CI stores the cache, with the hash of `models.toml` in the key.

After changes of the converter, rerun the full SBML test suite and commit the regenerated `testsuite/results.json` and `docs/testsuite.md`, see [Command line](sbml2jax/cli.md#sbml2jax-testsuite). Known gaps are documented in `sbml2jax/docs/conversion-issues.md`; fixing one updates the document and the results.

## Checks of hybridode

```bash
cd hybridode
uv sync --extra dev
uv run pytest                                  # unit tests
tox r -e ruff                                  # lint and format check
```

`sbml2jax` is a path dependency (`../sbml2jax`), so the CI workflow of `hybridode` also runs on changes of it.

### Tests of hybridode

| file | checks |
| --- | --- |
| `tests/test_package.py` | the package imports, double precision is enabled through `sbml2jax` |
| `tests/test_config.py` | the data and network files of `configs/` are read; a wrong or missing value is a `ConfigError`; the hash of a dataset changes with the data settings only; the options of the training and their defaults (`loss`, `weight_decay`, `seed`, `warmup`, `select`, `noise`, weights, `output_scale`) |
| `tests/test_setup_networks.py`, `tests/test_setup_ode.py`, `tests/test_tuning_fit.py` | the building blocks of `src/hybridode/setup/` and `src/hybridode/tuning/`: the network and the scaling, the solver `integrate` on problems with a known solution and its gradient, and the losses, the optimization and the saved weights on small regression problems; none of them needs a model |
| `tests/test_tuning_study.py` | the search space and the Sobol sampler (reproducible, a larger budget extends a smaller one, the files of `configs/tuning/` are read); studies of the variants B, D and E on the small test model with a few trials: the files of each trial, the failures by class (a loss which diverges, a step limit, a time limit of zero) counted while the study goes on, solver steps and self-consistency, repetition over seeds, the figures and the launch record |
| `tests/test_learning_curve.py` | the nested shares of the training patients (validation and test patients untouched) and the learning curve over the shares, with its file and figure |
| `tests/test_solver_checks.py` | counted evaluations of the right-hand side, the change at a tenth of the tolerances, the swap of the solver and the cost of D and E, and the report of the evaluation with and without these sections |
| `tests/test_reporting.py` | the summary report of a variant: its files are named by data, network, variant and time and never overwritten, the `.md` and the `.json` file hold the tuning (record, trials, the best trial over seeds, learning curve) and the evaluation (the three parts of the split, information criteria, solver, cost), the figures lie next to the report and are linked, several reports are combined into one, the reports folder of the module is ignored by git |
| `tests/test_data.py` | sampled patients are within their bounds and reproducible; the batched panel equals the simulation of each patient on its own; ids are checked against the model; noise, split by patient, saving and loading, the spread of the population from a reference sample |
| `tests/test_lotka_volterra.py` | the SBML model of the Lotka-Volterra bench through `sbml2jax` against the ODE solved by scipy, and its data file: the input of a trajectory is its two initial values |
| `tests/test_nn.py` | the network of the SimpleNN: both variants (B, C), scaled to the training patients, scaling constants are not trained; an unknown variant, or a time outside the data for the spline of C, is an error |
| `tests/test_metrics.py`, `tests/test_evaluation.py`, `tests/test_diagnostics.py` | the error formulas (RMSE, MAE, fold errors, coverage, skill) against hand-computed values and on a perfect and on a constant prediction, the result names the part of the split it was computed on; AUC, Cmax and tmax, the error model recovered from known noise, AIC and BIC from their formulas, the summary over seeds and what it refuses; the structure checks (drug before the dose, decreasing cumulative amounts), the optimistic mark of the training and validation parts, the figures of the evaluation and the learning curve are written |
| `tests/test_simple_nn_surrogate.py` | the variants B and C on the small test model from the configuration to the diagnosed run: files of the run, validation patients are predicted, diagnosis and evaluation on the test patients from saved weights, the training never uses the test patients, command line; a seed of the network file changes the initial weights, not the data; the mean squared error learns the panel; runs of the variant C; runs without a variant are `b_simple_nn`; `--variant` |
| `tests/test_walkthrough.py` | `notebooks/walkthrough_<variant>.ipynb` runs from the first to the last cell for the pairs of `tests/conftest.py`: the notebooks of variants A to E and the Lotka-Volterra notebook (`walkthrough_b_simple_nn.ipynb` for the data and network pairs of the tests, `absorption` with `mlp_32x2_nll` and `apixaban` with `mlp_64x3_nll`, the others for `absorption`) (the apixaban model is downloaded once), and the notebooks are committed without outputs; they follow the six steps configuration, model setup, model data, model tuning, model evaluation and report (for the mechanistic one the tuning is model fitting and model validation) and run with a tiny budget of the tuning (two trials, a few steps) |
| `tests/test_apixaban.py` | the ids of `configs/data/apixaban.toml` exist in the pinned apixaban model (downloads the model once) |

All tests but the last run without a network connection on `docs/content/examples/absorption.xml`, with the generated files in a temporary directory.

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
| `hybridode/notebooks/walkthrough_b_simple_nn.ipynb` | [Walk-through of the SimpleNN](models/walkthrough-b-simple-nn.md) |
| `hybridode/notebooks/walkthrough_c_spline.ipynb` | [Walk-through of the spline variant](models/walkthrough-c-spline.md) |
| `hybridode/notebooks/walkthrough_d_neural_ode.ipynb` | [Walk-through of the NeuralODE](models/walkthrough-d-neural-ode.md) |
| `hybridode/notebooks/walkthrough_e_latent_ode.ipynb` | [Walk-through of the LatentODE](models/walkthrough-e-latent-ode.md) |
| `hybridode/notebooks/walkthrough_lotka_volterra.ipynb` | [Walk-through of the Lotka-Volterra bench](models/walkthrough-lotka-volterra.md) |

Notebooks are committed without outputs. A later hybrid variant gets its own notebook, `walkthrough_<variant>.ipynb`, and a line in `docs/walkthroughs.sh`.

Some pages show files of the repository, included with `--8<--` (pymdownx.snippets), so they cannot go out of date:

| page | included file | regenerated by |
| --- | --- | --- |
| [SBML test suite](sbml2jax/testsuite.md) | `sbml2jax/docs/testsuite.md` | `sbml2jax-testsuite run` or `report` |
| [Conversion issues](sbml2jax/conversion-issues.md) | `sbml2jax/docs/conversion-issues.md` | edited by hand |
| [Home](index.md#a-first-simulation) | `sbml2jax/examples/first_simulation.py`, figure `docs/content/images/first-simulation.png` | `uv run python examples/first_simulation.py ../docs/content/images/first-simulation.png` in `sbml2jax/` |
| [Generated module](sbml2jax/generated-module.md) | `docs/content/examples/absorption.py` | `uv run sbml2jax ../docs/content/examples/absorption.xml -o ../docs/content/examples/absorption.py` in `sbml2jax/` |
| [B, SimpleNN](models/b-simple-nn.md) | `hybridode/configs/data/apixaban.toml`, `hybridode/configs/networks/mlp_64x3_nll.toml`, figure `docs/content/images/simple-nn-surrogate-fits.png` | `uv run python examples/simple_nn_surrogate.py configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml ../docs/content/images/simple-nn-surrogate-fits.png` in `hybridode/` |
| [Pinned models](sbml2jax/models.md) | `sbml2jax/examples/models/models.toml`, `sbml2jax/examples/verify_model.py` | edited by hand |

The workflow `.github/workflows/docs.yml` regenerates `docs/content/examples/absorption.py` and fails if it differs from the committed file, executes the walk-throughs, builds the site with `--strict` on every pull request, and publishes it to GitHub Pages on every push to `main`. The site is https://matthiaskoenig.github.io/neural-ode/; GitHub Pages is enabled in the settings of the repository (Pages, source "GitHub Actions").
