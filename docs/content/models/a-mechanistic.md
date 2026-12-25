# A · Mechanistic reference model

Variant A integrates the SBML equations with known initial values, covariates and rate parameters. It generates synthetic reference trajectories and provides the numerical baseline for the speed–accuracy comparison.

| question | the answer comes from |
| --- | --- |
| how good is a proxy? | errors against the simulated trajectory and, where available, independent observations |
| how fast is a proxy? | the time one simulated patient costs |
| what has to be reproduced? | the dose dependence and the effects of the patient characteristics |

## The apixaban model

The application of the thesis is the flattened whole-body model `apixaban_body_flat.xml`, downloaded at a [pinned commit and checksum](../sbml2jax/models.md) and verified against libRoadRunner in work package 1, see [Apixaban in detail](../sbml2jax/models.md#apixaban-in-detail):

- **51 states**: blood and organ plasma for apixaban and the metabolites M1 and M7, the tissue of lung and rest of the body, the hepatocytes, the intestinal lumen and colon, the excreted amounts, and three dosing states.
- **Elimination**: renal (filtration of the unbound fraction), hepatic (CYP3A4 and CYP3A5 to M2 and M7, sulfation of M2 to M1, biliary excretion) and intestinal (secretion by P-gp and BCRP).
- **Coagulation**: PT, INR, aPTT, mPT and the anti-Xa activity are algebraic functions of the venous plasma concentration `Cve_api` (Emax laws, the anti-Xa activity linear), not states.

The exposure grows **less than proportionally** with the dose, which the model explains by a saturated dissolution of the tablet. That single assumed law is what variant [G](g-pk-dynamics.md) replaces with a network.

## A second, small model

Nothing in this module may depend on one substance. A made-up one-compartment model with first-order absorption, linear elimination and an Emax effect (`docs/content/examples/absorption.xml`) runs through the same code in every test and in every walk-through. If a hidden assumption about apixaban creeps into the code, the small model is where it shows.

## What a simulation is

A simulation is one call: output times in, the outputs of the model at those times out. The initial values $u_0$ of a patient, for example the dose, are a **segment**, which starts the integration with them set; the parameters $p$ of a patient are **inputs**, set before it. Because `JaxModel` is an equinox module whose only array field are the inputs, the whole model is one differentiable pytree:

- `jax.jit` compiles the simulation once, and
- `jax.vmap` runs it for a batch of patients at once, which is how the synthetic data are generated, and
- `jax.grad` differentiates any result with respect to every number of the model, without finite differences.

The reference solver and the solver used to time A can be configured independently. Lotka–Volterra uses Tsit5. The stiff apixaban model uses Kvaerno5. See [Simulation](../sbml2jax/simulation.md).

## What is still missing

A treatment group which gets **repeated doses** cannot be simulated yet: a segment can only *set* a value, and a second oral dose has to *add* to what is left undissolved. Of the 116 treatment groups of the apixaban studies, 12 are of this kind. Until `sbml2jax` can add, they are loaded but left out of every comparison.

## Running it

Run `uv run hybridode train configs/absorption.toml --variant a_mechanistic` to save a reference run. The optional `--fit` flag explicitly requests calibration on training observations.

## Walk-through

The [mechanistic walkthrough](walkthrough-a-mechanistic.md) shows the state variables, trajectory inputs, observations, numerical convergence and reference diagnostics.

## References

The model itself:

> Myshkina M, *et al.*
> **Apixaban PBPK/PD model.**
> 2026.
> [doi:10.5281/zenodo.18877904](https://doi.org/10.5281/zenodo.18877904)

The reference simulator against which the conversion is verified:

> Welsh C, Xu J, Smith L, König M, Choi K, Sauro HM.
> **libRoadRunner 2.0: a high performance SBML simulation and analysis library.**
> *Bioinformatics.* 2023;39(1):btac770.
> [doi:10.1093/bioinformatics/btac770](https://doi.org/10.1093/bioinformatics/btac770)

All publications of the project are collected in [References](../references.md).
