# E, LatentODE: an ODE on a hidden state

Variant E keeps everything of [D](d-neural-ode.md) except the middle: the ODE no longer runs on the observables but on a state of its own, which has a fixed start and which a decoder reads.

| | D, NeuralODE-Proxy | E, LatentODE-Proxy |
| --- | --- | --- |
| state of the ODE | the observables | a latent state of `latent_size` components |
| networks | one, the right-hand side | two: right-hand side and decoder (an encoder only where an observable is an input) |
| initial value | known: the initial value of the patient where it varies, else a reference value of the training data | a trained vector, held at the known initial value by a residual in the loss (an encoder of $(u_0, p)$ sets it per patient where an observable has a varying initial value) |
| state has a meaning | yes | no |
| quantities which are not observed | cannot be represented | can be carried by the state |
| parameters, apixaban, width 64, depth 3 | 10639 | 28767 with the encoder of the old build, fewer now (measured again by the next run) |

## The model

The proxy carries a latent state $z \in \mathbb{R}^{n_z}$. Its initial value $z_0$ is a trained vector (an encoder $e_\phi$ of the inputs $(u_0, p)$ takes its place only where the input vector holds the initial value of an observable), a network $f_\theta$ is its right-hand side, and a decoder $d_\psi$ gives the observables:

$$
z(0) = z_0, \qquad
\frac{\mathrm{d} z}{\mathrm{d} \tau} = f_\theta\bigl(z(\tau),\, p\bigr), \qquad
\hat u(\tau) = d_\psi\bigl(z(\tau)\bigr)
$$

The scaled time $\tau$, the scaling of the inputs and the standardization of the observables are the same as in D; only the networks in the middle are new.

This is a **deterministic** latent ODE. It is not the variational model of Rubanova *et al.*, whose encoder reads a measured time series backwards in time and whose latent state is a distribution. That encoder has no counterpart here: at prediction time there is no time series, only a dose and a few covariates. The structural argument that does carry over is the one of Dupont *et al.*: there are simple functions a neural ODE cannot represent on the space of the observables alone, and giving the ODE more dimensions removes the obstacle, because in the larger space the trajectories need not cross.

## What it fixes about D

**The quantity nobody measures.** For a PBPK model the observables are not a sufficient state. The amount in the intestine drives the absorption and is never measured, so D has nowhere to put it and has no clock to stand in for it: the time is never an input. In E it is one of the $n_z$ components, learned rather than assumed away.

**The initial value.** The initial value of the observables is known, as in D, and the loss holds the decoded value of $z(0)$ at it (`start_error`). Where it is the same for every patient, $z_0$ is a trained vector. Where an observable has an initial value which varies between the patients (the dose of absorption, the populations of Lotka-Volterra) an encoder reads $(u_0, p)$ and sets the start per patient; that is built from the property of the data and not from the variant.

The right-hand side is autonomous, `time_input` is gone: the state can encode where on the curve the solution is.

## Three decisions

**The networks have the same hidden layers.** The network file names one `width` and one `depth`, and the right-hand side and the decoder (and the encoder, where there is one) use them; only `latent_size` is read in addition. The same file therefore serves B, D and E, which is what keeps the comparison fair. The price is in the parameter count: at equal width and depth E has more parameters than D (2.7 times with the encoder of the old build, fewer without it), and that belongs in any comparison which calls the two "the same size".

**`latent_size` is a structural choice, not a capacity knob.** For apixaban, going from 4 to 16 components changes the total parameter count by 11 percent, because the hidden layers of width 64 dominate. What it decides is what the state can carry. The default is 8 for apixaban, where the observables are strongly dependent on each other (plasma concentrations, the cumulative amounts in urine and feces, and five coagulation markers which follow the apixaban concentration), and 4 for the small absorption model with its 3 observables.

**The decoder starts small, not zero.** The weights of its last layer are scaled by 0.01 at initialization, so the first curves are flat near the mean of the measurements instead of wild. Zero would be wrong here, although the hybrid variants F to H use it: with a zero last layer the prediction does not depend on the latent state, so the gradient with respect to it vanishes and neither the encoder nor the right-hand side is trained in the first step.

## The same network file

```bash
cd hybridode
uv run hybridode train configs/absorption.toml configs/network.toml --variant e_latent_ode
```

As for every variant, `--variant` says how the network is used and the network file says nothing about it. The run directory is `<data>/<network>/<variant>/<time>-<commit>` and `run.json` records the variant.

## Result on the absorption model

> These numbers were measured before the time input and, for E, the encoder were removed (phase 3 of the model check). The small model had two observables then, and its parameter counts are those of the old build. They are measured again by the next run of each case.

Both variants on the small absorption model with the same file `network.toml` (32 x 2, 1500 Adam steps and 100 L-BFGS steps, loss `nll`), on the 32 validation patients, against the noise-free truth:

| observable | | D | E |
| --- | --- | --- | --- |
| C, the plasma concentration | R<sup>2</sup> | 0.9968 | 0.9997 |
| | NRMSE | 0.056 | 0.017 |
| E, the effect | R<sup>2</sup> | 0.9520 | 0.9992 |
| | NRMSE | 0.219 | 0.029 |

The effect is exactly where D was weak, and it is where the gain is largest: the NRMSE falls by a factor of 7.5. That fits the structural argument, because the effect lags behind the concentration, so its course is not a function of the observables at that time alone, and the latent state can carry what is missing. E has about 2.7 times the parameters at equal width and depth, which belongs next to the numbers.

## Result on apixaban

> These numbers were measured before the time input and, for E, the encoder were removed (phase 3 of the model check). The small model had two observables then, and its parameter counts are those of the old build. They are measured again by the next run of each case.

On the synthetic apixaban data (256 patients, 192 for training and 64 held out, 1441 times, 15 observables of an earlier build of the case) with width 64 and depth 3, loss `nll` and `mse`, `latent_size = 8`:

| | D | E |
| --- | --- | --- |
| worst observable, `nll` | 0.9725 (PT) | 0.9966 (PT) |
| NRMSE range, `nll` | 0.020 - 0.166 | 0.015 - 0.059 |
| worst observable, `mse` | 0.9975 (PT) | 0.9996 (INR) |
| NRMSE range, `mse` | 0.015 - 0.050 | 0.010 - 0.020 |
| parameters | 10692 | 28805 |
| training | 377 to 427 s | 1550 to 1651 s |

E with `mse` is the most accurate of all proxies on these data; the comparison with variants B and C is in the [overview](index.md#the-proxies-on-the-synthetic-apixaban-data). The observables that improve most are PT and aPTT, which lag behind the apixaban concentration, so they are not a function of the observables at the same time and D has no clock to approximate their course with.

The size of the latent state is a weak knob next to the choice of the loss. With `nll`, `latent_size` 4, 8 and 16 give a worst observable of 0.9957, 0.9966 and 0.9971 at 27773, 28805 and 30869 parameters. It is monotone, and it is about a tenth of what `nll` against `mse` is worth.

## What this variant cannot do

The latent state has **no meaning and is not unique**: other triples of start, right-hand side and decoder give the same observables, and the state can be rotated and rescaled as long as the decoder compensates. For a proxy, whose purpose is speed and accuracy, that is acceptable, but nothing can be read off the learned dynamics. This is the dividing line to variants F to H, where the network sits in a place which has a meaning.

In D the state is the observables, so the start is anchored in the data; here only the residual of the start in the loss ties $z(0)$ to the measured values at the first time. Everything else is as in D: no mass balance, no guarantee of positivity, one dose at time zero, and no guaranteed extrapolation.

## References

The latent ODE, of which this is the deterministic form:

> Rubanova Y, Chen RTQ, Duvenaud D.
> **Latent ordinary differential equations for irregularly-sampled time series.**
> *Advances in Neural Information Processing Systems.* 2019;32.
> [arXiv:1907.03907](https://arxiv.org/abs/1907.03907)

Why extra dimensions help:

> Dupont E, Doucet A, Teh YW.
> **Augmented neural ODEs.**
> *Advances in Neural Information Processing Systems.* 2019;32:3140-3150.
> [arXiv:1904.01681](https://arxiv.org/abs/1904.01681)

The form of the learned dynamics:

> Chen RTQ, Rubanova Y, Bettencourt J, Duvenaud D.
> **Neural ordinary differential equations.**
> *Advances in Neural Information Processing Systems.* 2018;31.
> [arXiv:1806.07366](https://arxiv.org/abs/1806.07366)

All publications of the project are collected in [References](../references.md).
