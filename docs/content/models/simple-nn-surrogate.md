# SimpleNN-Surrogate: a plain network

The first step of work package 2 has no hybrid model yet. A neural network learns the pharmacokinetics and pharmacodynamics of a panel of simulated patients, which the mechanistic model simulates. It sets up everything the hybrid variants need: the configuration of a case, the data generation, the networks, the loss, the training and the evaluation.

## The task

- **Panel data.** Many patients with one time course each, measured at common sampling times. The patients differ in the dose and in covariates, which are inputs of the mechanistic model.
- **One network, several inputs and outputs.** The network maps the dose and the covariates of a patient to all observables at once, pharmacokinetics and pharmacodynamics, in one of three [output forms](#output-forms).
- **Validation by patient.** A quarter of the patients is held out; no patient contributes measurements to both parts.

## Output forms

| output form | inputs of the network | outputs of the network |
| --- | --- | --- |
| `pointwise` (default) | time (linear and logarithmic), dose, covariates | the $K$ observables at that time |
| `grid` | dose, covariates | the observables at all $T$ sampling times of the data, $T \times K$ values |
| `grid_interpol` | dose, covariates | $M$ spline coefficients per observable, $M \times K$ values |

All are the same multilayer perceptron with the same hidden layers, loss, error model, training and metrics; only the first and the last layer differ in size. The outputs of all are scaled with one mean and standard deviation per observable over all times.

- `pointwise` predicts any time; a curve takes one call per time.
- `grid` predicts a whole curve in one call, but only on the time grid of the data file (`times` in `[simulation]`); other times give an error. A finer curve needs more times in the data file, which is another dataset. Figures join the predicted values linearly and mark them if they are few. Neighbouring times are independent outputs of the network, so a curve can be jagged.
- `grid_interpol` predicts a whole curve in one call as a sum of fixed cubic B-splines, $\hat y_k(t) = \sum_{m=1}^{M} c_{mk} B_m(t)$, with the coefficients $c_{mk}$ from the network. The curve is smooth by construction and exists at any time from the first to the last sampling time. The knots are equally spaced in $\log(1 + t / \Delta t)$ with the smallest sampling interval $\Delta t$, dense early. $M$ is `basis_functions` of `[network]` (12 by default): too few round off steep parts, too many let the curve wiggle.

The output form is not part of the network file: it is chosen with `--output` on the command line and with `OUTPUT` in the walk-through, and every run records it in `run.json`.

## Data and network are two files

The code contains no model ids, doses, units or covariates. A run is described by two TOML files: the **data** in `hybridode/configs/data/`, what is simulated and measured, and the **network and its training** in `hybridode/configs/networks/`, how it is learned. Another substance is another data file; another network or training is another network file, which learns the same data without simulating it again.

```toml
--8<-- "hybridode/configs/data/apixaban.toml"
```

```toml
--8<-- "hybridode/configs/networks/mlp_64x3_nll.toml"
```

The sampling times (`times`) are a list, or `{ start, stop, step }` with both ends included; both data files sample every minute. The ids of the dose target, the covariates and the observables are checked against the model before the simulation. `hybridode/configs/data/absorption.toml` with the smaller network `mlp_32x2_nll.toml` is the same SimpleNN-Surrogate on the small [example model](../sbml2jax/generated-module.md) of this documentation; the tests run it through the same code.

## Running it

```bash
cd hybridode
uv sync --extra dev
uv run hybridode train configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml   # several minutes on a CPU
uv run hybridode train configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml --output grid
uv run hybridode train configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml --output grid_interpol
```

| command | |
| --- | --- |
| `hybridode generate DATA` | simulates the panel of the data and saves it |
| `hybridode train DATA NETWORK [--output pointwise\|grid\|grid_interpol]` | generates the panel if it does not exist, trains the network on it and diagnoses it on the training and validation patients |
| `hybridode evaluate RUN` | evaluates a trained run on the test patients, once the model is chosen: adds `test` to its metrics and writes the figures of the test patients |

## Walk-through

[Walk-through of the SimpleNN-Surrogate](walkthrough-simple-nn-surrogate.md) follows the small run of `absorption` with `mlp_32x2_nll` through the four parts of a model, setup, data, tuning and evaluation, with the code of each step and its result. It is the notebook `hybridode/notebooks/walkthrough_simple_nn_surrogate.ipynb`, executed when the documentation is built; to run it yourself, open it with the environment of `hybridode/` (`uv sync --extra dev`) and choose the data, the network and the output form, for example `apixaban`, `mlp_64x3_nll` and `grid_interpol`, in its first code cell.

## Generated files are not in the repository

Datasets, weights, logs and figures are written below one directory, the environment variable `HYBRIDODE_RUNS` (default `~/.cache/hybridode/runs`). The repository holds what regenerates them: the code, the configuration files and the seed.

```text
$HYBRIDODE_RUNS/
├── datasets/apixaban-e6549c6840/dataset.npz     the panel; the hash names the data settings
└── apixaban/mlp/pointwise/20261201-151000-7472ac7/   a run: data, network, output form, time and commit
    ├── data.toml          the data as it was run
    ├── network.toml       the network and its training as they were run
    ├── run.json           output form, commit, seed, dataset, patients per part, chosen checkpoint, versions of the packages, device
    ├── weights.eqx        the trained network and error model
    ├── log.csv            training and validation loss
    ├── metrics.json       errors per observable on the training and validation patients, trained error model
    └── learning.png       (`hybridode evaluate` adds `test` and `evaluation` to the metrics and writes report.md, the tables metrics.tsv, metrics_observables.tsv, metrics_mappings.tsv and the figures goodness_of_fit.png, bland_altman.png, residual_boxplot.png, curves.png, test_fits.png, curve_parity.png)
```

The simulated data and the split are the same on every machine. The trained weights can differ in the last digits between a CPU and a GPU.

## How it works

1. **Population** (`hybridode.data.population`): the dose and the covariates of every patient are sampled from the distributions of the data file.
2. **Simulation** (`hybridode.data.simulate`): all patients are simulated with the mechanistic model in batches, with one function compiled by `jax.jit` and batched by `jax.vmap`, see [Compilation and batching](../sbml2jax/simulation.md#compilation-and-batching). Normal noise with $\sigma = a + b \cdot y$ is added per observable.
3. **Network** (`hybridode.setup.nn`, built from `hybridode.setup.mlp` and `hybridode.setup.scaling`): a multilayer perceptron on the dose and the covariates (and, in the `pointwise` form only, the time, linear and logarithmic), each standardized on the training patients; positive inputs over a ratio scale enter as logarithm. The scaling constants are part of the network and saved with it.
4. **Loss** (`hybridode.tuning.objective`): the negative log-likelihood of the measurements under the combined error model $\sigma_k = a_k + b_k \, |\hat y_k|$. The additive part $a_k$ and the proportional part $b_k$ of every observable are trained with the network. Missing measurements are masked. With `loss = "mse"` in the network file the loss is the mean squared error in units of the scale of each observable instead, which assumes a constant noise and leaves the error model untrained; `mse_log` is the same on the logarithms, so that small concentrations count as much as the peak. `[training.weights]` weighs the observables, and `noise = "fixed"` sets the error model to the noise of the data instead of training it.
5. **Training** (`hybridode.tuning.fit`): Adam on batches of patients with a decaying learning rate, then L-BFGS on all training patients. The returned model is the one with the lowest loss on the validation patients (with `select = "mse"` the lowest mean squared error of the standardized values, whatever is trained). `warmup` raises the learning rate from zero during the first part of the Adam steps; the log records the norm of the gradient at every evaluation. `weight_decay` above 0 in the network file makes the Adam phase AdamW, which decays the weight matrices (not the biases and the error model); `seed` in the network file sets the initial weights and the batches, by default they come from the seed of the data.
6. **Diagnosis** (`hybridode.tuning.diagnostics`) and **evaluation** (`hybridode.evaluation`): errors against the measurements and against the simulated values without noise (`hybridode.shared.metrics`; the normalized error and R2 relate to the spread of the population, simulated once from a reference sample, so that the parts of the split are comparable), on the training and validation patients while the model is chosen, on the test patients at the end, and the figures. The evaluation measures every part of the split in one format (RMSE and MAE, fold errors and the share within a factor, coverage, the errors in AUC, Cmax and tmax, the noise floor of the generating model, AIC and BIC under a common error model) and writes it as `report.md` with the definitions beside the numbers; the final numbers are the mean and spread over runs with fresh seeds (`hybridode.evaluation.summary`).

`fit` and the loss know nothing about the SimpleNN-Surrogate; the hybrid variants train with the same functions.

## Result for apixaban

256 simulated patients (192 for training, 64 for validation) take 2.5 to 20 mg and differ in body weight, renal function and degree of cirrhosis. The 15 observables are the venous plasma concentrations of apixaban and its metabolites M1 and M7, the amounts of apixaban, M1 and M7 in urine and of apixaban, M1, M2 and M7 in feces (M2 does not circulate in the blood), and the anti-Xa activity, PT, aPTT, INR and mPT, every minute over 24 hours (1441 sampling times). The figure and the first table are those of the `pointwise` network.

![Fits of four validation patients: measurements, mechanistic model and network for the 15 observables](../images/simple-nn-surrogate-fits.png)

Errors of the network against the mechanistic model without noise, on the validation patients:

| observable | R² | RMSE relative to the standard deviation | σ at the mean value, trained | in the data |
| --- | --- | --- | --- | --- |
| `Cve_api` | 1.000 | 0.016 | 1.8e-05 | 1.9e-05 |
| `Cve_m1` | 1.000 | 0.015 | 2.2e-06 | 2.2e-06 |
| `Cve_m7` | 1.000 | 0.017 | 5.5e-06 | 5.5e-06 |
| `Aurine_api` | 1.000 | 0.016 | 0.00012 | 0.00012 |
| `Aurine_m1` | 0.999 | 0.024 | 2.9e-06 | 2.8e-06 |
| `Aurine_m7` | 0.999 | 0.026 | 2.7e-06 | 2.6e-06 |
| `Afeces_api` | 1.000 | 0.015 | 0.00046 | 0.00045 |
| `Afeces_m1` | 0.999 | 0.028 | 4.2e-07 | 3.9e-07 |
| `Afeces_m2` | 1.000 | 0.018 | 1.8e-05 | 1.7e-05 |
| `Afeces_m7` | 0.999 | 0.024 | 1.5e-06 | 1.4e-06 |
| `antiXa_activity` | 1.000 | 0.017 | 0.11 | 0.11 |
| `PT` | 0.999 | 0.035 | 0.42 | 0.42 |
| `aPTT` | 0.999 | 0.028 | 0.9 | 0.9 |
| `INR` | 0.999 | 0.028 | 0.12 | 0.12 |
| `mPT` | 1.000 | 0.018 | 8.7 | 8.7 |

The three output forms on the same data and split, R² / RMSE relative to the standard deviation:

| observable | `pointwise` | `grid` | `grid_interpol` |
| --- | --- | --- | --- |
| `Cve_api` | 1.000 / 0.016 | 0.993 / 0.083 | 1.000 / 0.021 |
| `Cve_m1` | 1.000 / 0.015 | 0.992 / 0.087 | 1.000 / 0.016 |
| `Cve_m7` | 1.000 / 0.017 | 0.990 / 0.098 | 1.000 / 0.014 |
| `Aurine_api` | 1.000 / 0.016 | 0.991 / 0.092 | 1.000 / 0.012 |
| `Aurine_m1` | 0.999 / 0.024 | 0.994 / 0.077 | 1.000 / 0.014 |
| `Aurine_m7` | 0.999 / 0.026 | 0.993 / 0.082 | 1.000 / 0.013 |
| `Afeces_api` | 1.000 / 0.015 | 0.994 / 0.080 | 1.000 / 0.007 |
| `Afeces_m1` | 0.999 / 0.028 | 0.996 / 0.066 | 1.000 / 0.015 |
| `Afeces_m2` | 1.000 / 0.018 | 0.995 / 0.070 | 1.000 / 0.014 |
| `Afeces_m7` | 0.999 / 0.024 | 0.995 / 0.068 | 1.000 / 0.014 |
| `antiXa_activity` | 1.000 / 0.017 | 0.993 / 0.085 | 1.000 / 0.021 |
| `PT` | 0.999 / 0.035 | 0.954 / 0.216 | 0.999 / 0.024 |
| `aPTT` | 0.999 / 0.028 | 0.923 / 0.277 | 0.999 / 0.022 |
| `INR` | 0.999 / 0.028 | 0.720 / 0.529 | 0.999 / 0.033 |
| `mPT` | 1.000 / 0.018 | 0.964 / 0.189 | 1.000 / 0.019 |

| | `pointwise` | `grid` | `grid_interpol` |
| --- | --- | --- | --- |
| parameters of the network | 9743 | 1413615 | 20340 |
| training time on a CPU | 401 s | 99 s | 58 s |

- The network predicts patients it has not seen, and the training finds the size of the noise of every observable.
- Where the values of an observable stay in a narrow range (PT, aPTT, INR), the additive and the proportional part of the noise cannot be told apart; only their sum at the measured values is found.
- The network has no knowledge of the system. Where the noise is large relative to the effect (PT, aPTT, INR), the errors are largest, and it cannot predict outside the doses and covariates of the panel. This is the reason for the hybrid models: the mechanistic model gives the structure, and a network only replaces a term which is poorly known.

The figure and the table are regenerated by `uv run python examples/simple_nn_surrogate.py configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml ../docs/content/images/simple-nn-surrogate-fits.png` in `hybridode/`.

## References

The data this variant learns come from the mechanistic model:

> Myshkina M, *et al.*
> **Apixaban PBPK/PD model.**
> 2026.
> [doi:10.5281/zenodo.18877904](https://doi.org/10.5281/zenodo.18877904)

The networks and the optimizer:

> Kidger P, Garcia C.
> **Equinox: neural networks in JAX via callable PyTrees and filtered transformations.**
> *Differentiable Programming workshop at Neural Information Processing Systems.* 2021.
> [arXiv:2111.00254](https://arxiv.org/abs/2111.00254)

All publications of the project are collected in [References](../references.md).
