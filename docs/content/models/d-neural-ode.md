# D, NeuralODE: the network as the right-hand side

Variant D, the NeuralODE-Proxy, replaces the whole ODE system by a learned one. It is a proxy and not a hybrid model: no equation of the mechanistic model is kept. What changes against the [SimpleNN-Proxy](b-simple-nn.md) (variant B) is **what the network computes**, not the network itself.

| | B, SimpleNN-Proxy | D, NeuralODE-Proxy |
| --- | --- | --- |
| the network computes | the observables themselves | the **derivative** of the observables |
| the curve comes from | the network, one call per time | a **solver**, which integrates the derivative |
| state of the problem | none, every time stands on its own | the observables, carried through time |
| times which can be asked for | any | any time from the first one on |

## The model

The state of the proxy $u(t)$ are the $K$ observables themselves (the notation of the thesis: $u(t)$ the state, $p$ the parameters, $w(t)$ derived quantities, $y_\text{obs}(t)$ the measurement). One multilayer perceptron $f_\theta$ is their right-hand side, autonomous, and the parameters $p$ of a patient which vary are constant along the curve:

$$
\frac{\mathrm{d} u}{\mathrm{d} t} = f_\theta\bigl(u(t),\, p\bigr), \qquad u(0) = u_0
$$

Three decisions are in that formula.

**The initial value is known, not learned.** It is part of the problem, as in the mechanistic model, and no input of the right-hand side. An observable whose initial value varies between the patients (the dose of the absorption model, the populations of Lotka-Volterra) reads it from the inputs of the patient; for the others the start is a reference value of the training data, which is saved with the weights (`hybridode.setup.variants.initial`). A measurement of a single patient is noisy and is a value the model is supposed to predict, so it is never the start.

**The ODE runs in a scaled time.** The right-hand side works in $\tau = (t - t_\text{start}) / (t_\text{end} - t_\text{start})$, so the training interval is $[0, 1]$ and the derivatives are of order 1. Without it the derivatives carry the unit of the data, for apixaban per minute over 1440 minutes, which the solver and the optimizer both dislike.

**The ODE runs on standardized observables**, one mean and standard deviation per observable, so a concentration in mmol/l and a clotting time in seconds are the same size to the network.

## The time is not an input

A neural ODE does not need the time: the state determines the derivative, so the field is autonomous and the time is never an input of the network. That is a condition on the data. A single output which rises and falls, as the plasma concentration of the absorption model, occurs twice with opposite derivatives, and what tells them apart is the amount still in the gut, which is not observed. The dataset therefore needs a monotone or a second independent state in the output vector (the cumulative amounts of apixaban, the amount eliminated `Aelim` of the absorption example), and the clock is not added to repair a dataset which lacks one.

This is the **structural assumption** of the variant, and the reason it may fail: the observables must be a sufficient state. For apixaban the amount in the intestine drives the absorption and is not observed. The cumulative amounts in urine and feces carry part of that information, and how far it carries is a question for the experiment, not for the plan. Variant [E](e-latent-ode.md) answers it differently, with a hidden state of its own. The coagulation markers are functions of the plasma concentration, so as states they are redundant.

## Training with a growing horizon

A neural ODE trained on the whole time course from the start has a hard problem: an error early in the curve is carried along by the solver and grows, so the gradients are long and the first steps are unstable. The training therefore starts on the first part of the time courses and lengthens it stage by stage (`horizons` in the network file, for example `[0.25, 0.5, 1.0]`). The Adam steps are divided between the stages, L-BFGS runs on the last one, and the time axis is **cut** rather than masked, so the early stages are also cheaper.

Everything else is shared with variant B: the data, the loss with its trained error model, Adam followed by L-BFGS, the metrics and the figures.

## The same network file

The variant is a switch, not a property of the network:

```bash
cd hybridode
uv run hybridode train configs/absorption.toml configs/network.toml --variant d_neural_ode
```

`configs/network.toml` never distinguishes the variants. The same file serves B and D, which is what makes the comparison of the two fair: same width, same depth, same number of steps. One key of a network file is read only by the variants which solve an ODE and has a default, so a file written for variant B works unchanged: `horizons` in `[training]` (the former key `time_input` is an error). The tolerances of the solver and its step limit are the `[numerics]` of the data file, which the mechanistic model reads as well. The run directory is `<data>/<network>/<variant>/<time>-<commit>`, and `run.json` records the variant.

## Result for the small model

> These numbers were measured before the time input and, for E, the encoder were removed (phase 3 of the model check). The small model had two observables then, and its parameter counts are those of the old build. They are measured again by the next run of each case.

On `absorption` (128 patients, 241 sampling times; the numbers below are those of the old build with the plasma concentration and the effect only), validation R² against the simulated values without noise:

| network | loss | R², concentration | R², effect |
| --- | --- | --- | --- |
| width 32, depth 2, 1500 steps | `nll` | 0.995 | 0.944 |
| width 32, depth 2, 1500 steps | `mse` | 0.993 | 0.987 |
| width 64, depth 3, 3000 steps | `nll` | 0.997 | 0.991 |
| width 64, depth 3, 3000 steps | `mse` | 0.9985 | 0.9975 |

More capacity helps, and on these data the mean squared error is the better loss.

## Result for apixaban

> These numbers were measured before the time input and, for E, the encoder were removed (phase 3 of the model check). The small model had two observables then, and its parameter counts are those of the old build. They are measured again by the next run of each case.

On `apixaban` (256 patients, 1441 sampling times, 15 observables of an earlier build of the case, 192 training and 64 validation patients) with width 64 and depth 3, loss `nll` and `mse`, validation R² against the simulated values without noise:

| loss | best observable | worst observable | NRMSE |
| --- | --- | --- | --- |
| `nll` | 0.9996 | 0.9725 (PT) | 0.020 to 0.166 |
| `mse` | 0.9998 | 0.9975 (PT) | 0.015 to 0.050 |

The mean squared error is better on **every** observable here as well, and by more than a factor of three on the prothrombin time. The reason is in the loss itself: under `nll` the residual of an observable is divided by its error model, which is trained along with the network, so the training can lower the loss either by fitting the curve or by declaring the observable noisier than it is. For PT and aPTT it chose the second route, and their additive parts ran up to 0.26 and 0.41 although the data carry none. Under `mse` the weighting is the fixed scale of each observable.

Two qualifications: this is simulated data whose noise model is known, and R² measures the fit of the curve, not the calibration of the predicted uncertainty, which is what `nll` is for. The conclusion is therefore narrow: `mse` is the reference for comparing surrogates, `nll` stays for the questions in which the uncertainty is the answer. The failure of the error model is useful in itself, because an inflated additive part points at the observables the model does not fit.

Next to the other proxies on the same synthetic data, D is the weakest of the usable models: B and C reach a worst observable of 0.9988 and 0.9989 under the same loss, and [E](e-latent-ode.md) lifts PT to 0.9966 with `nll` and to 0.9996 with `mse`. The table is in the [overview](index.md#the-proxies-on-the-synthetic-apixaban-data). The weak observables are PT and aPTT, which lag behind the apixaban concentration, and that is the assumption of this variant failing: they are not a function of the observables at the same time.

## What this variant cannot do

It has no mass balance and no guarantee that a concentration starts at zero or stays positive. It knows one dose at time zero; further doses would have to enter as jumps of the state at the dosing times. Extrapolation outside the training data is not guaranteed. And it rests on the sufficiency of the observables as a state, which is false in general.

## Walk-through

[Walk-through of the NeuralODE-Proxy](walkthrough-d-neural-ode.md) follows one run through the six steps of the process: configuration, model setup (the right-hand side), model data (the data, the split, the scaling, the initial value and the solver), model tuning (one training run in stages, shown once, and four rounds of studies which choose the setting on the validation patients), model evaluation (the setting of the last round on the test patients) and report, each with its code and its result. It is the notebook `hybridode/notebooks/walkthrough_d_neural_ode.ipynb`.

## References

The form of the model:

> Chen RTQ, Rubanova Y, Bettencourt J, Duvenaud D.
> **Neural ordinary differential equations.**
> *Advances in Neural Information Processing Systems.* 2018;31.
> [arXiv:1806.07366](https://arxiv.org/abs/1806.07366)

The solver and the gradients through it:

> Kidger P.
> **On neural differential equations.**
> PhD thesis, University of Oxford. 2021.
> [arXiv:2202.02435](https://arxiv.org/abs/2202.02435)

All publications of the project are collected in [References](../references.md).
