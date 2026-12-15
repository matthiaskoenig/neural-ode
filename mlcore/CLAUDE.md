# CLAUDE.md

This file provides guidance when working with code in this repository.

## Project

`mlcore` holds the generic machine learning building blocks of the thesis
"Hybrid neural-network ODE models for PK/PD" (supervisor Matthias König):
networks, scaling, losses, optimization and checkpoints in JAX. `hybridode`
depends on it; it must not depend on `hybridode` or `sbml2jax` or know anything
about a mechanistic model, a substance or a panel of patients. Python >= 3.11
(`.python-version` is 3.13, CI tests 3.13 and 3.14), hatchling (version in
`src/mlcore/__init__.py`), environment pinned by `uv.lock`. Runtime
dependencies: `jax`, `numpy`, `equinox`, `optax`, `diffrax`.

## Repository

`mlcore` is a module of the monorepo `matthiaskoenig/neural-ode`; this
directory is a self-contained package (own `pyproject.toml`, `uv.lock`,
tests). Run all commands from `mlcore/`. CI: `.github/workflows/mlcore.yml`
(`working-directory: mlcore`, runs on changes under `mlcore/`); other modules
that depend on it also run their CI on such changes.

## Commands

```bash
uv sync --extra dev
uv run pytest          # unit tests (-n auto with pytest-xdist)
tox r -e ruff          # lint and format check
```

## Structure

- `src/mlcore/mlp.py` (`mlp`, `ACTIVATIONS`), `scaling.py` (`Scaler`, numpy
  constants which are saved but not trained), `loss.py` (`gaussian_nll`,
  `ErrorModel`, `mean_squared_error`), `fit.py` (`FitSettings`, `fit`,
  `is_trainable`), `checkpoint.py` (`save_weights`, `load_weights`),
  `ode.py` (`integrate`: solves `dy/dt = field(t, y, args)` with diffrax `Tsit5`
  and an adaptive step size, differentiable and traceable, so a network can be the
  right-hand side; the only module which knows diffrax).
- Importing `mlcore` enables double precision in JAX.

## Conventions

Same as the other modules: ruff with `.ruff.toml` (google docstrings), no em
dash, documented public functions, tests in `tests/` for every function.
