# LatentODE-Surrogate: an ODE on a hidden state

!!! info "Planned"
    Variant B2 is specified but not built yet. The walk-through follows with the implementation.

Variant B1 fails where the observables are not a sufficient state, which for a PBPK model is the normal case: the quantity which drives the absorption is in the gut and nobody measures it. Variant B2 answers that by giving the learned ODE a state of its own.

## The model

The surrogate carries a latent state $z \in \mathbb{R}^{n_z}$. An encoder $e_\phi$ sets its initial value from the inputs $x$ of the patient, a network $f_\theta$ is its right-hand side, and a decoder $d_\psi$ gives the observables:

$$
z(0) = e_\phi(x), \qquad
\frac{\mathrm{d} z}{\mathrm{d} t} = f_\theta\bigl(z(t),\, x\bigr), \qquad
\hat o(t) = d_\psi\bigl(z(t)\bigr)
$$

Three networks instead of one. The latent state can carry what is not observed, which is exactly what [B1](neural-ode-surrogate.md) lacks, and the initial value is learned rather than assumed, which removes B1's restriction to data whose start does not depend on the patient.

This is a **deterministic** latent ODE with the inputs of a patient as the encoder input. It is not the variational model of Rubanova *et al.*, whose encoder reads a measured time series backwards in time and whose latent state is a distribution; here there is no time series to read at prediction time, only the dose and the covariates.

## What has to be decided

- **The size $n_z$.** Too small cannot carry the hidden quantities, too large is hard to identify. Compared as a hyperparameter, starting around 8.
- **The decoder at the start.** Its weights are initialized small, so the first curves are flat rather than wild.
- **Whether the states of the mechanistic model are used as additional targets.** Giving the latent state a meaning would make it interpretable, at the price of no longer being a purely data-driven baseline.

## What it buys and what it costs

$z$ has no meaning and is not unique: other encoders, right-hand sides and decoders give the same observables. That is acceptable for a surrogate, whose purpose is speed and accuracy rather than interpretation, but it ends any hope of reading something off the learned dynamics. Everything else is as in B1: solved with diffrax, trained through the solver with a growing horizon, no mass balance, no guarantee of positivity, one dose at time zero.

## References

> Rubanova Y, Chen RTQ, Duvenaud D.
> **Latent ordinary differential equations for irregularly-sampled time series.**
> *Advances in Neural Information Processing Systems.* 2019;32.
> [arXiv:1907.03907](https://arxiv.org/abs/1907.03907)

> Chen RTQ, Rubanova Y, Bettencourt J, Duvenaud D.
> **Neural ordinary differential equations.**
> *Advances in Neural Information Processing Systems.* 2018;31.
> [arXiv:1806.07366](https://arxiv.org/abs/1806.07366)

All publications of the project are collected in [References](../references.md).
