# A, the mechanistic model: the baseline

Every model of this chapter is measured against the mechanistic model: the published ODE system, converted to JAX by [`sbml2jax`](../sbml2jax/index.md) and solved with diffrax. It is not a model of the thesis but the thing the thesis compares with, in three different ways:

| question | the answer comes from |
| --- | --- |
| how good is a proxy? | the agreement of the mechanistic model with the measurements of the clinical studies |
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
- `jax.vmap` runs it for a batch of patients at once, which is how the panels of simulated patients are generated, and
- `jax.grad` differentiates any result with respect to every number of the model, without finite differences.

The solver is `Kvaerno5`, implicit, because a whole-body PBPK model is stiff. See [Simulation](../sbml2jax/simulation.md).

## What is still missing

A treatment group which gets **repeated doses** cannot be simulated yet: a segment can only *set* a value, and a second oral dose has to *add* to what is left undissolved. Of the 116 treatment groups of the apixaban studies, 12 are of this kind. Until `sbml2jax` can add, they are loaded but left out of every comparison.

## Running it

Variant A is fitted, not trained. `uv run hybridode train configs/absorption.toml configs/network.toml --variant a_mechanistic [--starts N --iterations N]` fits the parameters of `[parameters]` to the training patients in the stages of the data file, validates the fit on the validation patients and writes a run directory `<data>/<network>/a_mechanistic/<time>-<commit>` with the same record (`run.json`) as the other variants, the estimates, `validation.json` and the result of the multistart of every stage. The network file is read for its name only, so that every variant of a case has the same call. The evaluation on the test patients is the step Model evaluation of the walk-through; `hybridode evaluate` does not take a run of A.

## Walk-through

[Walk-through of the mechanistic model](walkthrough-a-mechanistic.md) runs all of this on one case: one patient, the states behind the observables, the dose dependence, the covariate scans, the sensitivities $\partial \log \mathrm{AUC} / \partial \log x$ and the time per simulated patient (the setup, which has no counterpart in the report of the published fit), the panel of the data file and the data of the fit with the split (the data), the fit of the parameters on the training curves with its profiles and the model validation on the validation curves (the tuning: model fitting and model validation, no network is trained), the measures on the test patients in the format of every model and the treatment groups of the studies against their measurements and against the predictions published by the authors (the evaluation), and the summary of the fit (the report). It is the notebook `hybridode/notebooks/walkthrough_a_mechanistic.ipynb`.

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
