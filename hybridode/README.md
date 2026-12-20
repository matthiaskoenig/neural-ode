# hybridode

Hybrid neural-network ODE models for PK/PD in JAX, work package 2 of the
M.Sc. thesis "Hybrid neural-network ODE models for PK/PD". Neural networks
replace poorly known terms of a mechanistic ODE model which
[`sbml2jax`](../sbml2jax) generates from SBML. The plan is described in the
[documentation](../docs/content/models/index.md).

Everything specific to a substance (SBML model, inputs, outputs, dosing,
covariates) is configuration, so the same code applies to another model
without changes.

## Installation

```bash
cd hybridode
uv sync --extra dev
uv run pytest
```

## SimpleNN-Surrogate: a plain network on a simulated panel

```bash
uv run hybridode train configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml
uv run hybridode train configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml --output grid
uv run hybridode train configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml --output grid_interpol
```

simulates the patients of Simulated Data with the apixaban model, trains a network
on it and evaluates it on patients which were held out, see the
[documentation](../docs/content/models/simple-nn-surrogate.md). A run is a data file of
`configs/data/` and a network file of `configs/networks/`. The network has three
output forms: `pointwise` (default; time and patient to the observables at that
time), `grid` (patient to the whole curve on the time grid of the data) and
`grid_interpol` (patient to a smooth spline curve). Generated files (datasets, weights, logs, figures) are not part of
the repository: they are written below `HYBRIDODE_RUNS` (default
`~/.cache/hybridode/runs`). `notebooks/walkthrough_simple_nn_surrogate.ipynb` follows a run
(by default `absorption` with `mlp_32x2_nll`) through every step, with the
code and the result of each.

```
configs/         data/: what is simulated and measured; networks/: the network and its training;
                 tuning/: the search spaces of the rounds of the tuning
notebooks/       walkthrough_simple_nn_surrogate.ipynb: the SimpleNN-Surrogate step by step
examples/        scripts which regenerate the figures of the documentation
src/hybridode/
  data/          the data: its configuration, population, simulation of the panel, noise, split, files
  setup/         the model: configuration of the learning, networks and scaling, solver, the variants,
                 the saved model of a run, where runs go
  tuning/        the objective, the optimization, seeds, a training run and its diagnosis;
                 studies of the tuning: search space, trials, repetition, figures, launch record
  evaluation/    the trained run on the test patients: measures, report, figures, summary over seeds
  shared/        what the tuning and the evaluation share: the error formulas and the style of the figures
  cli.py         the command `hybridode`
```

## License

MIT, see [LICENSE](LICENSE).
