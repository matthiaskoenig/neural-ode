# CLAUDE.md

Monorepo of the M.Sc. thesis "Hybrid neural-network ODE models for PK/PD"
(supervisor Matthias König). Every top-level directory is a module: a
self-contained Python package with its own `pyproject.toml`, `uv.lock`,
`tests/`, `CLAUDE.md` and a CI workflow `.github/workflows/<module>.yml` that
runs with `working-directory: <module>` and only on changes under it. Run the
commands of a module from its directory.

- `sbml2jax/`: SBML to JAX converter and the roadrunner / SBML test suite
  verification (work package 1), see `sbml2jax/CLAUDE.md`.
- `hybrid/`: neural networks in the mechanistic model, data generation and
  training (work package 2), see `hybrid/CLAUDE.md`.
- `docs/`: the documentation site, not a module: pages in `docs/content/`,
  `zensical.toml` and the build tools (`pyproject.toml`, `uv.lock`); run
  `uv sync`, `sh walkthroughs.sh` (pages from the walk-through notebooks of
  the modules) and `uv run zensical build --strict` from `docs/`.

New modules (hybrid models, PEtab SciML export) go into new top-level
directories and depend on `sbml2jax` as a package, not by importing its files.
Status reports for the supervisor are local files in `reports/<date>/`
(markdown, Word, PDF), which is ignored by git: never commit a report or put
it into `docs/`.
`.pre-commit-config.yaml` at the root serves all modules; ruff uses the
`.ruff.toml` of each module.
