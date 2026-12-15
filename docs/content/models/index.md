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
| [B2, LatentODE-Surrogate](latent-ode-surrogate.md) | the whole ODE system and $g$ | latent state, dose, covariates | derivative of the latent state | latent ODE | built, trained on the small model |
| [C, Pharmacodynamics](pharmacodynamics.md) | the effect equations in $g$ | plasma concentration | coagulation markers | hybrid in the observation | planned |
| [D, Parts of the ODE system](ode-terms.md) | single rate terms | states or covariates | rate, or a factor of a rate | UDE, or hybrid in a parameter | planned |
| [E, Coupled networks](coupled-networks.md) | several terms at once | as in C and D | as in C and D | several networks in one model | planned |

The progression is deliberate: no mechanism at all (A), learned dynamics without mechanism (B), the mechanism kept and only the observation replaced (C), a network inside the ODE system (D), several of them at once (E). A and B are surrogates, which say how much a purely learned model can do and how fast it is; C, D and E are the hybrid models proper.

## What all of them share

- **Data**: panels of virtual patients from `hybridode.data` (population, simulation with `sbml2jax`, noise, split by patient), and the measurements of clinical studies through `hybridode.data.studies` for validation and for fitting the hybrid terms.
- **Loss**: the negative log-likelihood with a trained combined error model, or the mean squared error (`hybridode.mlcore.loss`).
- **Training**: Adam, or AdamW, on batches of patients, then L-BFGS on all training patients; the model with the lowest validation loss is kept (`hybridode.mlcore.fit`).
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
