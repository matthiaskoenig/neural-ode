# H, differential equation proxy, PINN: a learned term without a solver

!!! info "Planned"
    Variant H is specified but not built yet. The walk-through follows with the implementation.

Variant H learns the same single term as variant [G](g-pk-dynamics.md), a rate inside the right-hand side or a factor of a parameter, but takes the ODE solver out of the training loop. This is an inverse physics-informed neural network (PINN) in the sense of [Raissi *et al.*](../references.md#hybrid-models).

## The model

A second network, the **state surrogate** $u_\phi$, approximates the trajectories directly, $u(t) \approx u_\phi(t)$, while $\mathrm{NN}_\theta$ is the unknown term inside the right-hand side $f$. The time derivative of $u_\phi$ comes from automatic differentiation. Because $M$ trajectories with different initial values $u_0^{(m)}$ and parameters $p^{(m)}$ are trained together, the surrogate has to tell them apart: it is one conditioned network $u_\phi(t, u_0, p)$, or one surrogate per trajectory which all share $\mathrm{NN}_\theta$.

## The loss

The data enter through $\mathcal{L}_\text{data}$, the ODE as a soft constraint on collocation points $t_1^c, \dots, t_J^c$, and the initial value as a penalty, with the scale matrix $S$ of the states:

$$
\mathcal{L}_\text{H}(\phi, \theta) = \mathcal{L}_\text{data}(u_\phi) + \lambda_\text{ode}\,\mathcal{L}_\text{ode} + \lambda_0\,\mathcal{L}_\text{ic}
$$

$$
\mathcal{L}_\text{ode} = \frac{1}{M J} \sum_{m,j} \Bigl\lVert S^{-1}\Bigl(\frac{\mathrm{d} u_\phi^{(m)}}{\mathrm{d} t}(t_j^c) - f\bigl(u_\phi^{(m)}(t_j^c),\, p^{(m)},\, \mathrm{NN}_\theta\bigr)\Bigr)\Bigr\rVert^2, \qquad
\mathcal{L}_\text{ic} = \frac{1}{M} \sum_m \bigl\lVert S^{-1}\bigl(u_\phi^{(m)}(t_0) - u_0^{(m)}\bigr)\bigr\rVert^2
$$

Writing the surrogate as $u_0 + (t - t_0)\,\check u_\phi(t)$ makes the initial value a hard constraint and removes $\mathcal{L}_\text{ic}$. After the training $u_\phi$ is discarded: a prediction for new $(u_0, p)$ integrates the hybrid ODE $f(\cdot\,; \mathrm{NN}_\theta)$ with a standard solver.

## What it costs

- The ODE and the conservation laws hold only up to the residual of the penalty, so the term learned here can behave differently once it is integrated exactly.
- The three parts of the loss compete: PINN losses on stiff or multiscale dynamics suffer from spectral bias and unbalanced gradients, and $J$, $\lambda_\text{ode}$ and $\lambda_0$ are sensitive.
- The surrogate $u_\phi$ is fitted to all $M$ trajectories and then thrown away; the time is an input of the surrogate during training, so it is not autonomous.

The comparison with G is the point of the variant: the same term, once through a solver and once without.

## References

> Raissi M, Perdikaris P, Karniadakis GE.
> **Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.**
> *Journal of Computational Physics.* 2019;378:686-707.
> [doi:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045)

All publications of the project are collected in [References](../references.md).
