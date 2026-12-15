"""Generic machine learning building blocks in JAX.

Networks (`mlp`), scaling of inputs and outputs (`scaling`), losses (`loss`),
the optimization (`fit`), saved weights (`checkpoint`) and the differentiable
ODE solver (`ode`). Nothing here knows a mechanistic model, a substance or a
panel of patients: the modules train the arrays of any equinox pytree on a
loss.

The subpackage is the lower layer of `hybridode` and must not import from the
rest of it; `.ruff.toml` next to this file enforces that. Double precision is
enabled by the parent package.
"""
