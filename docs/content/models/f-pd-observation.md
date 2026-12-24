# F, algebraic equation proxy: a learned effect model

!!! info "Planned"
    Variant F is specified but not built yet. The walk-through follows with the implementation.

With variant F the hybrid models proper begin. The ODE system stays exactly as published, and a network replaces only the algebraic law $w(t) = h(u(t))$ of a derived quantity, the step from the state $u(t)$ to the effects.

## What it replaces

In the apixaban model the coagulation markers are **not states**: PT, INR, aPTT and mPT are Emax functions of the venous plasma concentration of apixaban ($C$, `Cve_api`), and the anti-Xa activity is linear in it. The shape of these laws is an assumption. The pharmacokinetics are well determined by the plasma, urine and feces data; the effect laws are fitted to far fewer points. That makes them the natural first candidate for a network.

Because the effects are algebraic, a **static** network replaces them, and no gradient has to run through the solver. If an effect had dynamics of its own, it would become a term of the right-hand side, which is variant [G](g-pk-dynamics.md). The effect is slaved to the concentration and does not act back on the ODE system, so no solver is needed in the loss:

$$
\hat o(t) = g_\theta\bigl(y(t)\bigr) \qquad \text{or} \qquad
\frac{\mathrm{d} E}{\mathrm{d} t} = h_\theta\bigl(y(t),\, E(t)\bigr)
$$

## The network

One multilayer perceptron with shared hidden layers (1 input, two hidden layers of 16, `tanh`) gives all effects at once; derived quantities such as ratios to the baseline are computed from its outputs rather than learned separately. For every marker $X$ with its mechanistic law $X^\text{mech}$ and its value without the drug $X_\text{ref}$:

$$
X(C) = X^\text{mech}(C) \cdot \exp\bigl(E_\theta^X(C) - E_\theta^X(0)\bigr), \qquad
\text{anti-Xa}(C) = \text{anti-Xa}^\text{mech}(C) \cdot \exp\bigl(h_\theta(C)\bigr)
$$

The network acts **on** the mechanistic law, not instead of it. With a zero last layer the hybrid model is then exactly the published model at the start, which is the rule for every hybrid variant here. Subtracting the output at $C = 0$ keeps $X(0) = X_\text{ref}$ whatever the weights do: without the drug there is no effect.

## Two details which matter

**The input scale.** The concentration spans orders of magnitude between the peak and the terminal phase. The network input is $\log(1 + C / C_\text{scale})$, standardized: that resolves the low concentrations, stays finite at $C = 0$ and is monotone in $C$.

**Monotonicity.** A higher concentration of an anticoagulant does not shorten the clotting time, but nothing in a network enforces that, and the data are noisy enough to let it happen. A penalty on the negative part of $\partial E_\theta^X / \partial C$, evaluated on a grid of concentrations over the measured range by automatic differentiation, keeps the learned effects monotone.

## Open

The plan lists six network outputs for five markers. Either INR is derived from PT through the ratio to the reference PT and the sixth output is spare, or a sixth marker is intended. To be fixed together with the list of observables.

## References

> Myshkina M, *et al.*
> **Apixaban PBPK/PD model.**
> 2026.
> [doi:10.5281/zenodo.18877904](https://doi.org/10.5281/zenodo.18877904)

> Rackauckas C, Ma Y, Martensen J, Warner C, Zubov K, Supekar R, Skinner D, Ramadhan A, Edelman A.
> **Universal differential equations for scientific machine learning.**
> *arXiv.* 2020;2001.04385.
> [arXiv:2001.04385](https://arxiv.org/abs/2001.04385)

All publications of the project are collected in [References](../references.md).
