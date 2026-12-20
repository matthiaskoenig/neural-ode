# Models

!!! info "Work package 2, in progress"
    The models are built in the module `hybridode/`, which imports `sbml2jax` as a package; the converter itself stays unchanged. Done so far: the [SimpleNN-Surrogate](simple-nn-surrogate.md) (variant A), the [NeuralODE-Surrogate](neural-ode-surrogate.md) (variant B1) and the [LatentODE-Surrogate](latent-ode-surrogate.md) (variant B2).

A mechanistic model has a state $y$, parameters $p$ and a right-hand side $f$. The inputs $x$ of a patient (dose and covariates) enter the parameters or the initial state, and the observables $o$ follow from the state through the observation function $g$:

$$
\frac{\mathrm{d} y}{\mathrm{d} t} = f\bigl(t, y; p(x)\bigr), \qquad
y(0) = y_0(x), \qquad
o(t) = g\bigl(y(t); p(x)\bigr)
$$

The variants differ in **which of these parts a neural network replaces**. Nothing in the code is specific to a substance: model, states, parameters and observables are configuration.

## The variants

| variant | the network replaces | network input | network output | kind | status |
| --- | --- | --- | --- | --- | --- |
| [Mechanistic model](mechanistic-model.md) | nothing: the baseline everything is compared with | | | published ODE model | done |
| [A, SimpleNN-Surrogate](simple-nn-surrogate.md) | the whole ODE system and $g$ | dose, covariates (and time) | observables at one time, on a fixed grid or as a spline | data-driven surrogate | done |
| [B1, NeuralODE-Surrogate](neural-ode-surrogate.md) | the whole ODE system and $g$ | observables, dose, covariates | derivative of the observables | neural ODE | built, trained on the small model and on apixaban |
| [B2, LatentODE-Surrogate](latent-ode-surrogate.md) | the whole ODE system and $g$ | latent state, dose, covariates | derivative of the latent state | latent ODE | built, trained on the small model and on apixaban |
| [C, Pharmacodynamics](pharmacodynamics.md) | the effect equations in $g$ | plasma concentration | coagulation markers | hybrid in the observation | planned |
| [D, Parts of the ODE system](ode-terms.md) | single rate terms | states or covariates | rate, or a factor of a rate | UDE, or hybrid in a parameter | planned |
| [E, Coupled networks](coupled-networks.md) | several terms at once | as in C and D | as in C and D | several networks in one model | planned |

The same variants run on a small, complete bench, the predator-prey model of Lotka and Volterra, where the mechanistic model, B1 and B2 are tuned and evaluated side by side in minutes: see the [walk-through](walkthrough-lotka-volterra.md).

The progression is deliberate: no mechanism at all (A), learned dynamics without mechanism (B), the mechanism kept and only the observation replaced (C), a network inside the ODE system (D), several of them at once (E). A and B are surrogates, which say how much a purely learned model can do and how fast it is; C, D and E are the hybrid models proper.

## The surrogates on the apixaban panel

> These numbers were measured before the time input and, for B2, the encoder were removed (phase 3 of the model check). The rows of B1 and B2 are of the old build, and the parameter count of B2 is smaller now. They are measured again by the next run of apixaban.

All runs below use the same simulated panel (256 patients, 192 for training and 64 held out, 1441 times, 15 observables) and the same network files: width 64, depth 3, 4000 Adam steps and 300 L-BFGS steps. The numbers are measured on the held-out patients against the noise-free truth; the parameter count is the network alone, without the error model.

| model | loss | parameters | training | worst observable | NRMSE range |
| --- | --- | --- | --- | --- | --- |
| A, `pointwise` | nll | 9785 | 403 s | 0.9988 (PT) | 0.015 - 0.035 |
| A, `grid` | nll | 1413653 | 101 s | 0.7201 (INR) | 0.066 - 0.529 |
| A, `grid_interpol` | nll | 20378 | 59 s | 0.9989 (INR) | 0.007 - 0.033 |
| B1, NeuralODE | nll | 10692 | 427 s | 0.9725 (PT) | 0.020 - 0.166 |
| B1, NeuralODE | mse | 10692 | 377 s | 0.9975 (PT) | 0.015 - 0.050 |
| B2, LatentODE | nll | 28805 | 1550 s | 0.9966 (PT) | 0.015 - 0.059 |
| B2, LatentODE | mse | 28805 | 1651 s | **0.9996 (INR)** | **0.010 - 0.020** |

Four things follow from this table.

**The loss decides more than the architecture.** Between `nll` and `mse` the worst observable moves by far more than between the variants: B1 from 0.9725 to 0.9975, B2 from 0.9966 to 0.9996. Under `nll` the error model is trained with the network, so the optimizer can lower the loss by declaring an observable noisier instead of fitting it, and it does exactly that for PT and aPTT, whose simulated data have no additive noise at all. `mse` weights each observable by its fixed scale and that route does not exist. `nll` stays where the predicted uncertainty is the answer, not the curve.

**`grid` is not a serious form on this panel.** 1441 times times 15 observables is an output layer of 21615 values, learned from 192 patients, which is why it is the only form that fails. It stays in the code because it is the honest baseline of "predict the whole curve at once", but it is left out of the comparisons that follow.

**Interpolation is not where the ODE variants win.** A `grid_interpol` reaches the accuracy of B2 with a third of the parameters and a twenty-fifth of the training time: on a fixed time window of a simulated panel, the shape of a curve is a few spline coefficients, and nobody has to differentiate through a solver. The case for B1 and B2 has to be made elsewhere - extrapolation beyond the time window, repeated doses, a state that carries over - and that is still to be measured.

**B2 fixes what B1 could not represent.** Under the same loss and the same network file, B2 lifts the worst observable from 0.9725 to 0.9966 and cuts the largest NRMSE from 0.166 to 0.059. PT and aPTT lag behind the apixaban concentration, so their course is not a function of the observables at the same time alone, which is exactly the assumption B1 makes. The price is 2.7 times the parameters and about 3.6 times the training time.

The size of the latent state is a weak knob next to this. With `nll`, 4, 8 and 16 components give a worst observable of 0.9957, 0.9966 and 0.9971 at 27773, 28805 and 30869 parameters: monotone, but a tenth of the effect of the loss.

## What all of them share

- **Data**: panels of simulated patients from `hybridode.data` (population, simulation with `sbml2jax`, noise, split by patient), and the measurements of clinical studies through `hybridode.data.studies` for validation and for fitting the hybrid terms.
- **Loss**: the negative log-likelihood with a trained combined error model, or the mean squared error (`hybridode.tuning.objective`).
- **Training**: Adam, or AdamW, on batches of patients, then L-BFGS on all training patients; the model with the lowest validation loss is kept (`hybridode.tuning.fit`).
- **Networks**: the same network files in `hybridode/configs/networks/` for every variant. A network file describes the network and its training only, never a variant; `--variant` of `hybridode train` says how the network is used. Only this makes the variants comparable on equal terms.

The hybrid variants C, D and E share in addition:

- **They start as the mechanistic model.** Every network enters as a factor $\exp(\mathrm{NN})$ or as a deviation $1 + \mathrm{NN}$ and its last layer is initialized to zero, so at the start the hybrid model is exactly the published model. A test checks this for every variant.
- **Gradients through the simulation**: `JaxModel` of `sbml2jax` is an equinox module, so a network can be a field of it and the loss is differentiated through the diffrax solver.
- **Small networks**: a few hundred weights, because the mechanism carries most of the structure.

## Where the network acts in sbml2jax

[`JaxModel`](../sbml2jax/simulation.md) is an equinox module, so networks can be added as fields and are trained together with the inputs `p`. Each variant uses one point of it:

| variant | where the network acts |
| --- | --- |
| A, B1, B2 | nowhere: the mechanistic model only generates the data |
| C | replaces output columns after `simulate` |
| D, covariates | changes the inputs `p` before `initial(p)` |
| D, absorption | overrides `rhs(t, y, c)`: the network output of the states replaces a constant in `c`, then the mechanistic `rhs` is called |
| E | several of the above at once |

## Export

The variants cover the placements which [PEtab SciML](https://petab-sciml.readthedocs.io) ([Persson *et al.* 2026](../references.md#hybrid-models)) provides: pre-initialization hybridization (D as a covariate model), networks in the observables (C) and networks in the right-hand side (D as a UDE, and E as a combination). In work package 4 the models are exported in this format and loaded and reproduced in an independent tool. See the [Roadmap](../roadmap.md).
