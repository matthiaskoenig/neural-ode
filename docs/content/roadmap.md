# Roadmap

The thesis builds a simulator for hybrid PK/PD models in which neural networks replace poorly known terms of a mechanistic ODE model. It starts from the apixaban PBPK/PD model ([Myshkina *et al.* 2026](references.md#models)), implements the hybrid simulator in JAX independently of existing hybrid-modelling tools, verifies it against libRoadRunner, and exports the final models in the PEtab SciML format so they can be exchanged.

Every work package is a module of the monorepo: a self-contained Python package in a top-level directory with its own `pyproject.toml`, lock file, tests and CI workflow. New modules depend on `sbml2jax` as a package.

| work package | content | module | status |
| --- | --- | --- | --- |
| 1 | SBML to differentiable JAX code, diffrax simulation, verification against roadrunner and the SBML test suite | [`sbml2jax`](sbml2jax/index.md) | done: apixaban model verified, 1442 of 1823 test suite cases pass |
| 2 | hybrid models: the variants from a purely learned proxy to networks inside the apixaban model, training and validation | [`hybridode`](api/hybridode.md) | in progress: A to E done |
| 3 | evaluation of the hybrid models against the mechanistic model and the data | | planned |
| 4 | export of the hybrid models in PEtab SciML | | planned |

## Work package 1: the mechanistic baseline

- [x] Conversion of core SBML, comp models and function definitions into JAX code
- [x] Simulation with diffrax, dosing by segments
- [x] Gradients with respect to every number of the model
- [x] Apixaban model: all outputs match roadrunner, gradients match finite differences
- [x] Published models pinned to a commit and a checksum instead of copies; glimepiride and dapagliflozin models verified with the same test
- [x] SBML test suite run with a regression gate in CI
- [x] Events as diffrax events (root finding and restart, inside JAX), output times which may be traced, and the further functions of the conversion adopted from sbmlode, see [Adopted from sbmlode](sbml2jax/sbmlode.md)

## Work package 2: hybrid models

One new module, `hybridode/`, which puts the networks into the model; its source is divided into the data and the three parts of a model (`setup/`, `tuning/`, `evaluation/`), with the reports (`reporting/`) on top. It imports `sbml2jax` as a package; the converter stays unchanged. The variants go from a purely learned proxy to networks inside the ODE system, see [Models](models/index.md).

- [x] Prerequisite: simulation compiled with `jax.jit` and batched with `jax.vmap` over subjects and doses
- [x] Prerequisite: data generation (population, simulation, noise, split by patient) and the training pipeline (loss with a trained error model, Adam then L-BFGS, checkpoints, metrics and figures)
- [x] Prerequisite: a loader for the measurements of clinical studies with the conditions of their treatment groups, checked against the predictions of the published model
- [x] Variant A, the mechanistic model: the published ODE system, fitted, the baseline of every comparison, see [A](models/a-mechanistic.md)
- [x] Variant B, SimpleNN: a network predicts the observables themselves, one time at a time, see [B](models/b-simple-nn.md)
- [x] Variant C, SimpleNN with splines: the same network predicts the coefficients of a spline curve, see [C](models/c-spline.md)
- [x] Variant D, NeuralODE: the network is the right-hand side of an ODE whose state are the observables, solved with diffrax and trained through the solver
- [x] Variant E, LatentODE: an ODE on a hidden state with a fixed start, decoder
- [ ] Comparison of A to E on the same synthetic data
- [ ] Prerequisite of the hybrid variants: a test that every hybrid model equals the mechanistic model at initialization
- [ ] Variant F, algebraic equation proxy: a network maps the plasma concentration to PT, INR, aPTT, mPT and anti-Xa, replacing the Emax and linear laws
- [ ] Variant G, differential equation proxy (UDE), covariates: a network maps renal function, cirrhosis, body weight and age to scaling factors of the renal and hepatic clearance, evaluated once before the simulation
- [ ] Variant G, differential equation proxy (UDE), absorption: a network for the dissolution rate of the tablet in the right-hand side of the ODE system, evaluated in every solver step
- [ ] Variant H, differential equation proxy (PINN): the term of G learned without a solver, with a state surrogate and the ODE as a penalty on collocation points
- [ ] Variant I, coupled networks: several of these networks in one model, trained first alone and then together through the solver

## Work package 3: evaluation

- [ ] Comparison of the mechanistic model (A) and the variants B to I, also outside the training data (left-out treatment groups and doses), with the error measures of the field (fold error, share within a factor of two, errors in AUC, Cmax and tmax)
- [ ] Speed of the proxies D and E against the mechanistic model and libRoadRunner, with the training cost reported separately
- [ ] Uncertainty of the predictions: choose a method, implement it and check the coverage of the intervals
- [ ] Interpretation of the learned terms, e.g. the dissolution rate of variant G compared with the saturation law of the mechanistic model

## Work package 4: PEtab SciML export

- [ ] Export of the hybrid models in [PEtab SciML](https://petab-sciml.readthedocs.io): variant G as a covariate model as pre-initialization hybridization, F in the observables, G as a UDE in the right-hand side of the ODE system
- [ ] Loading and reproducing the exported models in an independent tool

## Principles

- Open-source tools only, public code and models.
- Every result can be regenerated from the repository: committed lock files, generated reports, and examples which write the figures of this documentation.
