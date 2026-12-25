# CLAUDE.md

Guidance for working with the `hybridode` package.

## Project

`hybridode` integrates neural networks into mechanistic PK/PD ODE models (M.Sc. thesis *Hybrid Neural-Network ODE Models for PK/PD*, supervisor Matthias König). It is a self-contained package inside the `matthiaskoenig/neural-ode` monorepo (own `pyproject.toml`, `uv.lock`, `tests/`).

- **Dependencies:** Imports `sbml2jax` as a path dependency (`../sbml2jax` via `[tool.uv.sources]`); never import files from `../sbml2jax` directly.
- **Stack:** Python >= 3.11 (`.python-version` 3.13; CI tests 3.13 & 3.14), `hatchling`, `uv`, `jax`, `numpy`, `equinox`, `optax`, `diffrax`, `scipy`.
- **Methodology docs:** Detailed mathematical definitions and protocols live in `../local/thesis-docs/` (`01-introduction.md` to `06-report.md`); published pages live in `../docs/content/models/`.

## Commands

Run all commands from `hybridode/`:

```bash
uv sync --extra dev
uv run pre-commit install

uv run pytest          # unit tests (pytest-xdist; uses temp HYBRIDODE_RUNS fixture)
tox r -e ruff          # lint and format check

uv run hybridode generate configs/absorption.toml
uv run hybridode train configs/apixaban.toml configs/network.toml --variant b_simple_nn
uv run hybridode evaluate <run-directory>
```

## Conventions

- **Package dependency direction:** Strictly acyclic, five packages (`tests/test_architecture.py` checks it): `data/` has no internal imports; `setup/` imports `data/` (inside it `config` before `blocks` before `variants` before `io`); `tuning/` and `evaluation/` import `setup/` and `data/` (never each other); `reporting/` imports all of them and is imported by none. `tuning/`, `evaluation/` and `reporting/` never name a variant: they read the `VariantSpec` of `setup/variants/` (role, `trained`, `uses_solver`, `can_extrapolate`, `diagnostics`). Do **not** rename `data/`, `setup/`, `tuning/`, `evaluation/`, `reporting/` to match the six workflow steps.
- **No substance-specific code:** Model files, species/parameter IDs, doses, units, and covariates belong exclusively in `configs/`. Tests run on the compact `absorption` model (`configs/absorption.toml`, `configs/network.toml`) to catch hidden assumptions; the Lotka-Volterra bench (`configs/lotka_volterra.toml`) is the second small case.
- **Configuration boundaries:** The six files of `configs/` are flat. `absorption.toml`, `lotka_volterra.toml` and `apixaban.toml` own the data of one system: the data regime (`regime = "noise_free"` or `"noisy"`), the initial values `[initial]` ($u_0$) and parameters `[parameters]` ($p$) with their distributions, `vary_parameters` (whether the parameters differ between the patients as known inputs, or keep their value in the model and are fitted by A), `[split]` (60/20/20 `train`/`valid`/`test`), `[numerics]` (ODE solver tolerances), the fit (`[fit]`) and, for apixaban, the clinical studies (`[studies]`); every quantity which belongs to one system goes there and nowhere else. `network.toml` is the neutral start of every network (architecture and training only; it never names a variant and has no solver tolerances or `time_input`); `tuning.toml` has the four rounds of the tuning protocol as sections `01_numerics` to `04_capacity` (their search spaces, roles and budgets), and `evaluation.toml` is the evaluation protocol (seeds, measures, checks, thresholds of the claims), read by `evaluation/protocol.py`.
- **JAX & numerics:** Compile simulations with `jax.jit` and batch with `jax.vmap` over subjects/doses (concrete output times). Autonomous ODE vector fields (`A, D, E, G, I`) never take explicit time $t$ as an input. `diffrax` is encapsulated in `setup/blocks/ode.py`.
- **Scientific guardrails:** Fixed random seeds everywhere; hybrid models (**F–I**) start identically from the mechanistic baseline (zero-initialized final layer, guarded by unit tests); the `test` split is touched exclusively in `evaluation/`; metrics and figures always cover the full observable vector; reduced-budget runs are demonstrations and never enter cross-variant comparisons.
- **Walkthrough notebooks:** Every variant notebook (`notebooks/walkthrough_<variant_id>.ipynb`) follows the six workflow headings below, places its parameter groups in its `parameters`-tagged cell: six for B to E and the model comparison (model, data, split, numerics, the budget of the tuning rounds, display; the evaluation protocol is one file and not chosen), a seventh for A, whose group on the evaluation is a comment on its tables, and must stay synchronized with `tests/test_walkthrough.py`.

## Git

- **Fork workflow:** Development runs on a personal fork (`origin`) of `matthiaskoenig/neural-ode`; keep branches synced with `upstream` and never push directly to `upstream`.
- **Never commit generated artifacts:** Datasets, weights, logs, run figures, and reports go under `HYBRIDODE_RUNS` or `hybridode/.reports/` (gitignored). Only documentation figures belong in `../docs/content/images/`.
- **Notebooks:** Always commit walkthrough notebooks **without cell outputs** (`../docs/walkthroughs.sh` executes them for the docs site).
- **CI:** `.github/workflows/hybridode.yml` runs from `working-directory: hybridode` on changes under `hybridode/` or `sbml2jax/`. Pre-commit config is `.pre-commit-config.yaml` at the repo root.

## Repo Overview

### Model Variants (A–I)

| Variant | ID (`setup.config`) | Class & summary | Status |
| :--- | :--- | :--- | :--- |
| **A** | `a_mechanistic` | Mechanistic reference, simulated forward with its known parameters (no network; optional calibration via `tuning/fitting/` with `--fit`) | Implemented |
| **B** | `b_simple_nn` | SimpleNN-Proxy: direct MLP, pointwise $(t, u_0, p) \mapsto u(t)$ | Implemented |
| **C** | `c_spline` | Spline-Proxy: direct MLP predicting cubic B-spline coefficients | Implemented |
| **D** | `d_neural_ode` | NeuralODE-Proxy: autonomous Neural ODE on observables/states | Implemented |
| **E** | `e_latent_ode` | LatentODE-Proxy: autonomous Latent ODE with decoder (and encoder where needed) | Implemented |
| **F** | — | Algebraic equation proxy (mechanistic PK + neural PD readout) | Planned |
| **G** | — | Differential equation proxy, UDE (solver-based hybrid ODE) | Planned |
| **H** | — | Differential equation proxy, inverse PINN (solver-free training) | Planned |
| **I** | — | Hybrid with multiple coupled networks (solver-based) | Planned |

### Unified Six-Step Workflow

Every variant and walkthrough notebook follows the same six steps:

`1. Configuration` → `2. Model Setup` → `3. Model Data` → `4. Model Tuning` → `5. Model Evaluation` → `6. Report`

Step 4 keeps class-specific sub-steps: the heading is **Model tuning: fitting and validation** for Variant **A** (`tuning/fitting/`) and **Model tuning: training, validation, and selection** for Variants **B–I** (`tuning/`): one training run shown once, then the rounds of the tuning (the sections `01_numerics` to `04_capacity` of `configs/tuning.toml`, B and C without the numerics round), each a study of trials which starts from the setting of the round before it (`tuning/rounds.py`). All variants share the same 60/20/20 split (`train`/`valid`/`test`) across three data regimes (noise-free Synthetic Data, noisy / partially observed Synthetic Data, Clinical Study Data). The walk-through of each variant notebook is self-contained and does not refer to the notebook of another variant; the switch `VARY_PARAMETERS` is offered by the notebooks of B to E and of the model comparison, not by A.

### Directory Layout

- `configs/`: the flat TOML files: one data file per system (`absorption`, `lotka_volterra`, `apixaban`), `network.toml`, `tuning.toml` (the rounds `01_numerics` to `04_capacity`) and `evaluation.toml`.
- `src/hybridode/data/`: Data configs, population sampling, simulation, splits (`SyntheticData`, `FitData`), and clinical study loader (`HYBRIDODE_STUDIES`).
- `src/hybridode/setup/`: `config` (the learning configuration), `blocks/` (building blocks: `mlp`, `scaling`, `error_model`, `ode`, `initial`, `weights`, `metrics`, `numerics`, `plotting`), `variants/` (one module per variant, `base.py` with `VariantSpec` and `TrainedModel`, the registry `REGISTRY` and `build`) and `io/` (the directory of a run, `checkpoint`, `load`).
- `src/hybridode/tuning/`: Losses (`objective`), Adam/L-BFGS fitting (`fit`, `train`), diagnostics, the study layer (`space` with roles and cells, `study` with the lower envelope and the choice of the numerics, `rounds` with one round and the setting it hands on, `repeat`, `learning_curve`, `study_plots`, `record`) and `fitting/`: the differentiable fit of the mechanistic model of Variant **A** (`objective`, `optimize`, `stages`, `strategy`, `identifiability`, `recovery`, `run.py`).
- `src/hybridode/evaluation/`: Test-split evaluation, the evaluation protocol (`protocol.py`), PK/PD & solver checks, information criteria (AIC/BIC), the recovery of the parameters, the deep ensemble, multi-seed summaries, 0.7.0 fit metrics and plots, and evaluation figures.
- `src/hybridode/reporting/`: the Single-Variant Report with its five sections (`summary_report`, `evaluation_section`, `claims`, `text`), the Cross-Variant Comparison Report (`comparison`) and the PDF of either (`pdf`), each written into a folder of its own below `hybridode/.reports/`, named by time, variant (or `comparison`) and system; a report of fewer final runs than the protocol asks is a demonstration and never enters a comparison.
- `notebooks/`: Per-variant walkthroughs (`walkthrough_<variant_id>.ipynb`), `walkthrough_model_comparison.ipynb` (every variant on one system, `DATA` chooses it), and `walkthrough_a_studydataexploration.ipynb` (the Clinical Study Data of A, which needs a local copy of the study data and is no page of the docs).
- `tests/`: Unit and walkthrough tests (isolated via temporary `HYBRIDODE_RUNS`).
