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

## SimpleNN-Proxy and Spline-Proxy (B and C): a plain network on synthetic data

```bash
uv run hybridode train configs/apixaban.toml configs/network.toml   # variant b_simple_nn
uv run hybridode train configs/apixaban.toml configs/network.toml --variant c_spline
```

simulates the patients of Synthetic Data with the apixaban model, trains a network
on it and evaluates it on patients which were held out, see the
[documentation](../docs/content/models/b-simple-nn.md). A run is a data file and a
network file of `configs/`. The network is
used in two variants: B, `b_simple_nn` (default; time and patient to the observables at that
time) and C, `c_spline` (patient to a smooth spline curve). Generated files (datasets, weights, logs, figures) are not part of
the repository: they are written below `HYBRIDODE_RUNS` (default
`~/.cache/hybridode/runs`). `notebooks/walkthrough_b_simple_nn.ipynb` follows a run
(by default `absorption` with `network.toml`) through every step, with the
code and the result of each.

```
configs/         flat: absorption, lotka_volterra, apixaban (what is simulated and measured), network.toml
                 (the network and its training), tuning.toml (the rounds of the tuning), evaluation.toml
notebooks/       walkthrough_<variant>.ipynb: every variant step by step, e.g. walkthrough_b_simple_nn.ipynb
src/hybridode/
  data/          the data: its configuration, population, simulation of the synthetic data, noise, split, files
  setup/         the model: configuration of the learning, building blocks (networks, scaling, solver),
                 the variants, the saved model of a run, where runs go
  tuning/        the objective, the optimization, a training run and its diagnosis; studies of the
                 tuning: search space, trials, repetition, figures, launch record; fitting/: the fit
                 of the mechanistic model
  evaluation/    the trained run on the test patients: protocol, measures, report, figures, summary over seeds
  reporting/     the Single-Variant Report, the Cross-Variant Comparison Report and their PDF
  cli.py         the command `hybridode`
```

## License

MIT, see [LICENSE](LICENSE).
