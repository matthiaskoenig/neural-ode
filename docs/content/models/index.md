# Models

!!! info "Work package 2, in progress"
    The models are built in the module `hybridode/`, which imports `sbml2jax` as a package; the converter itself stays unchanged. Done so far: the [mechanistic model](a-mechanistic.md) (variant A), the [SimpleNN](b-simple-nn.md) (variants B and C), the [NeuralODE](d-neural-ode.md) (variant D) and the [LatentODE](e-latent-ode.md) (variant E).

A mechanistic model has a state $u(t)$, parameters $p$ and a right-hand side $f$, which is autonomous: the time enters only through the state. A patient is given by the initial values $u_0$ and the parameters $p$ which differ between the patients; derived quantities $w(t) = h(u(t))$ follow from the state without a rate equation of their own. The observables $y(t)$ are the full vector $(u, w)$ or a projection of it, and the measurement $y_\text{obs}(t)$ is that vector with noise, and with gaps in the regime `noisy` of the data:

$$
\frac{\mathrm{d} u}{\mathrm{d} t} = f\bigl(u(t), p\bigr), \qquad
u(0) = u_0, \qquad
w(t) = h\bigl(u(t)\bigr), \qquad
y_\text{obs}(t) = y(t) + \text{noise}
$$

The variants differ in **which of these parts a neural network replaces**. Nothing in the code is specific to a substance: model, states, parameters and observables are configuration.

## The variants

| variant | the network replaces | network input | network output | kind | status |
| --- | --- | --- | --- | --- | --- |
| [A, mechanistic model](a-mechanistic.md) | nothing: the reference everything is compared with, the published ODE model, simulated with its known parameters | | | published ODE model | done |
| [B, SimpleNN-Proxy](b-simple-nn.md) | the whole ODE system and $h$ | $t$, $u_0$, $p$ | $y(t)$ at that time | data-driven proxy, pointwise | done |
| [C, Spline-Proxy](c-spline.md) | the whole ODE system and $h$ | $u_0$, $p$ | $y$ as a spline over the time | data-driven proxy, spline | done |
| [D, NeuralODE-Proxy](d-neural-ode.md) | the whole ODE system and $h$ | the observables as state, $p$ ($u_0$ is the start) | derivative of the observables | neural ODE | built, trained on the small model and on apixaban |
| [E, LatentODE-Proxy](e-latent-ode.md) | the whole ODE system and $h$ | latent state, $p$ ($u_0$ sets the start) | derivative of the latent state | latent ODE | built, trained on the small model and on apixaban |
| [F, algebraic equation proxy](f-pd-observation.md) | the algebraic laws $h$ of derived quantities | plasma concentration | coagulation markers | hybrid in the observation | planned |
| [G, differential equation proxy, UDE](g-pk-dynamics.md) | single rate terms | states or covariates | rate, or a factor of a rate | UDE, or hybrid in a parameter | planned |
| [H, differential equation proxy, PINN](h-pinn.md) | the same term as G, trained without a solver | $t$, $u_0$, $p$ (state surrogate), states (term) | the state, and the term | inverse PINN | planned |
| [I, coupled networks](i-coupled-networks.md) | several terms at once | as in F and G | as in F and G | several networks in one model | planned |

One walk-through runs every variant on one system, side by side and on the same trunk, up to one report per variant and the comparison of all of them: the [comparison of the variants](walkthrough-model-comparison.md). Its default is a small, complete bench, the predator-prey model of Lotka and Volterra, where the mechanistic model (A, which has no parameters to tune there) and the tuned B to E are compared in minutes; the same notebook runs on the absorption model and on apixaban.

The progression is deliberate: the mechanism alone (A), no mechanism at all (B and C), learned dynamics without mechanism (D and E), the mechanism kept and only an algebraic law replaced (F), a network inside the ODE system (G), the same term learned without a solver (H), several networks at once (I). B to E are surrogates, which say how much a purely learned model can do and how fast it is; F to I are the hybrid models proper.

## The proxies on the synthetic apixaban data

> These numbers were measured before the time input and, for E, the encoder were removed (phase 3 of the model check). The rows of D and E are of the old build, and the parameter count of E is smaller now. They are measured again by the next run of apixaban.

All runs below use the same synthetic data (256 patients, 192 for training and 64 held out, 1441 times, 15 observables of an earlier build of the case) and the same network files: width 64, depth 3, 4000 Adam steps and 300 L-BFGS steps. The numbers are measured on the held-out patients against the noise-free truth; the parameter count is the network alone, without the error model.

| model | loss | parameters | training | worst observable | NRMSE range |
| --- | --- | --- | --- | --- | --- |
| B, SimpleNN-Proxy | nll | 9785 | 403 s | 0.9988 (PT) | 0.015 - 0.035 |
| C, Spline-Proxy | nll | 20378 | 59 s | 0.9989 (INR) | 0.007 - 0.033 |
| D, NeuralODE-Proxy | nll | 10692 | 427 s | 0.9725 (PT) | 0.020 - 0.166 |
| D, NeuralODE-Proxy | mse | 10692 | 377 s | 0.9975 (PT) | 0.015 - 0.050 |
| E, LatentODE-Proxy | nll | 28805 | 1550 s | 0.9966 (PT) | 0.015 - 0.059 |
| E, LatentODE-Proxy | mse | 28805 | 1651 s | **0.9996 (INR)** | **0.010 - 0.020** |

A form which predicted all values at the sampling times at once was removed after it failed on these data.

Three things follow from this table.

**The loss decides more than the architecture.** Between `nll` and `mse` the worst observable moves by far more than between the variants: D from 0.9725 to 0.9975, E from 0.9966 to 0.9996. Under `nll` the error model is trained with the network, so the optimizer can lower the loss by declaring an observable noisier instead of fitting it, and it does exactly that for PT and aPTT, whose simulated data have no additive noise at all. `mse` weights each observable by its fixed scale and that route does not exist. `nll` stays where the predicted uncertainty is the answer, not the curve.

**Interpolation is not where the ODE variants win.** C reaches the accuracy of E with a third of the parameters and a twenty-fifth of the training time: on a fixed time window of synthetic data, the shape of a curve is a few spline coefficients, and nobody has to differentiate through a solver. The case for D and E has to be made elsewhere - extrapolation beyond the time window, repeated doses, a state that carries over - and that is still to be measured.

**E fixes what D could not represent.** Under the same loss and the same network file, E lifts the worst observable from 0.9725 to 0.9966 and cuts the largest NRMSE from 0.166 to 0.059. PT and aPTT lag behind the apixaban concentration, so their course is not a function of the observables at the same time alone, which is exactly the assumption D makes. The price is 2.7 times the parameters and about 3.6 times the training time.

The size of the latent state is a weak knob next to this. With `nll`, 4, 8 and 16 components give a worst observable of 0.9957, 0.9966 and 0.9971 at 27773, 28805 and 30869 parameters: monotone, but a tenth of the effect of the loss.

## What all of them share

- **Data**: synthetic data of simulated patients from `hybridode.data` (population, simulation with `sbml2jax`, noise, split by patient), and the measurements of clinical studies through `hybridode.data.studies` for validation and for fitting the hybrid terms.
- **Loss**: the negative log-likelihood with a trained combined error model, or the mean squared error (`hybridode.tuning.objective`).
- **Training**: Adam, or AdamW, on batches of patients, then L-BFGS on all training patients; the model with the lowest validation loss is kept (`hybridode.tuning.fit`).
- **Networks**: the same network file `hybridode/configs/network.toml` for every variant. A network file describes the network and its training only, never a variant; `--variant` of `hybridode train` says how the network is used. Only this makes the variants comparable on equal terms.

The hybrid variants F to I share in addition:

- **They start as the mechanistic model.** Every network enters as a factor $\exp(\mathrm{NN})$ or as a deviation $1 + \mathrm{NN}$ and its last layer is initialized to zero, so at the start the hybrid model is exactly the published model. A test checks this for every variant.
- **Gradients through the simulation**: `JaxModel` of `sbml2jax` is an equinox module, so a network can be a field of it and the loss is differentiated through the diffrax solver.
- **Small networks**: a few hundred weights, because the mechanism carries most of the structure.

## Where the network acts in sbml2jax

[`JaxModel`](../sbml2jax/simulation.md) is an equinox module, so networks can be added as fields and are trained together with the inputs `p`. Each variant uses one point of it:

| variant | where the network acts |
| --- | --- |
| B, C, D, E | nowhere: the mechanistic model only generates the data |
| F | replaces output columns after `simulate` |
| G, covariates | changes the inputs `p` before `initial(p)` |
| G, absorption | overrides `rhs(t, y, c)`: the network output of the states replaces a constant in `c`, then the mechanistic `rhs` is called |
| H | as G, with a state surrogate which is discarded after the training |
| I | several of the above at once |

## Export

The variants cover the placements which [PEtab SciML](https://petab-sciml.readthedocs.io) ([Persson *et al.* 2026](../references.md#hybrid-models)) provides: pre-initialization hybridization (G as a covariate model), networks in the observables (F) and networks in the right-hand side (G as a UDE, H as its solver-free form and I as a combination). In work package 4 the models are exported in this format and loaded and reproduced in an independent tool. See the [Roadmap](../roadmap.md).
