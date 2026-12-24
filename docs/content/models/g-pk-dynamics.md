# G, differential equation proxy, UDE: learned rate terms

!!! info "Planned"
    Variant G is specified but not built yet. The walk-through follows with the implementation.

Variant G puts a network inside the ODE system. The structure of the model, its mass balances and all its other equations stay; one poorly known term is learned. This is a universal differential equation in the sense of [Rackauckas *et al.*](../references.md#hybrid-models).

## Two forms

A term of the right-hand side which depends on the state is replaced by a network and evaluated in **every solver step**. A parameter $p$ which depends on the quantities $c$ of a patient (covariates) instead gets a learned factor and is evaluated **once before the simulation**:

$$
\frac{\mathrm{d} u}{\mathrm{d} t} = f\bigl(u(t), p, \mathrm{NN}_\theta(u)\bigr)
\qquad \text{or} \qquad
p(c) = p^\text{mech}(c) \cdot \exp\bigl(\mathrm{NN}_\theta(c)\bigr)
$$

In both the network output enters a **rate, not a state**, and through a positive function. That is what keeps the physics: no drug is created or destroyed, no rate turns negative, and with a zero last layer the model starts as the published one.

## Candidate 1: renal and hepatic clearance

The published model lets the patient characteristics act through fixed laws: the renal excretion of apixaban is linear in the renal function, cirrhosis acts on the liver only through `f_cirrhosis`, the body weight scales organ volumes and flows, and age has no effect at all. These are simple assumptions, and how strongly a covariate changes the exposure is exactly what the studies in special populations measure.

A small network of the covariates

$$
c = \Bigl( \log f_\text{renal},\; f_\text{cirrhosis},\; \log\frac{\mathrm{BW}}{\mathrm{BW}_\text{ref}},\; \frac{\text{age} - \mu_\text{age}}{s_\text{age}} \Bigr) \in \mathbb{R}^4
$$

(4 inputs, two hidden layers of 8, 2 outputs, 130 weights) gives two log factors, which scale the mechanistic rates of the renal excretion and the hepatic metabolism. A healthy reference patient has $c$ close to zero; renal function and body weight enter as logarithms because they live on a ratio scale. Five of the 51 equations are affected, their form unchanged, and the two factors are constant in time.

Data: the studies in renal and hepatic impairment and on body weight. With few groups, the evaluation is on left-out groups, and the learned factors are compared with a simple parametric covariate model.

## Candidate 2: absorption of the tablet

Apixaban shows a less than dose-proportional exposure at high doses, which the published model explains by a saturated dissolution. With the undissolved dose $D_\text{tab}$ (a state), its molar mass $M_r$, the dissolution rate constant $K_\text{a,dis}$ and the half-saturation dose $D_{50}$:

$$
v_\text{tab}^\text{mech} = \frac{K_\text{a,dis}}{60} \cdot \frac{D_\text{tab}/M_r}{1 + D_\text{tab}/D_{50}}, \qquad
k^\text{mech}(D_\text{tab}) = \frac{K_\text{a,dis}}{60} \cdot \frac{1}{1 + D_\text{tab}/D_{50}}
$$

The saturation law $1/(1 + D/D_{50})$ is one assumed form among many. A small network (2 inputs, two hidden layers of 8, 1 output, 105 weights) learns a log correction of the rate constant from the scaled undissolved dose and the time since the dose:

$$
v_\text{tab} = k^\text{mech}(D_\text{tab}) \cdot \exp\bigl(\mathrm{NN}_\theta(D_\text{tab}/D_{50},\; t_\text{dose})\bigr) \cdot \frac{D_\text{tab}}{M_r}
$$

Why this form:

- **Mass balance.** The network changes only the flux between the undissolved dose and the intestinal lumen, so everything that leaves the tablet arrives in the lumen.
- **Non-negative, and zero without a dose.** The exponential is positive and $D_\text{tab} \ge 0$, so the flux cannot turn negative and is zero for $D_\text{tab} = 0$, whatever the network does. It cannot move drug back into the tablet.
- **Smooth.** `tanh` keeps the right-hand side smooth, which the adaptive step size and the implicit solver need.

$D_\text{tab}$ is a state, so the network is evaluated in every solver step and inside the Jacobian of the implicit solver. This is the most expensive network of the thesis, and in `sbml2jax` terms the hybrid model overrides `rhs(t, y, c)`: the network output replaces the constant `GU__Ka_dis_api`, then the mechanistic right-hand side is called. That is also the principle of PEtab SciML, where a network output replaces a model parameter.

**Open**: whether the time since the dose stays an input. It lets the rate change during the dissolution, which the state alone cannot express, but it weakens the interpretation as a rate law of the state, and with several doses it needs a definition.

Data: the dose escalation studies from 2.5 to 50 mg, which show the saturation, and tablet against oral solution, where the solution bypasses the dissolution and so fixes the rest of the absorption. A test on Synthetic Data simulates data with a *different* saturation law and checks that the network recovers it; in work package 3 the learned rate is plotted against $D_\text{tab}$ and compared with the assumed law.

## References

> Rackauckas C, Ma Y, Martensen J, Warner C, Zubov K, Supekar R, Skinner D, Ramadhan A, Edelman A.
> **Universal differential equations for scientific machine learning.**
> *arXiv.* 2020;2001.04385.
> [arXiv:2001.04385](https://arxiv.org/abs/2001.04385)

> Persson S, Snelling B, Philipps M, Weindl D, Cvijovic M, Hasenauer J, Pathirana D, Fröhlich F.
> **PEtab SciML: an exchange format for specifying and training dynamic scientific machine learning models.**
> *arXiv.* 2026;2608.20184.
> [arXiv:2608.20184](https://arxiv.org/abs/2608.20184)

All publications of the project are collected in [References](../references.md).
