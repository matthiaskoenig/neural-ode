"""What the weights of a model are: its floating point JAX arrays, not the numpy constants."""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp


def is_trainable(leaf: Any) -> bool:
    """Whether a leaf of a model is trained: floating point JAX arrays, not numpy constants."""
    return isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.inexact)


def count_weights(model: Any) -> int:
    """The number of free parameters of a model: the size of its trained arrays.

    The same rule counts the weights of a network, the fitted parameters of the mechanistic model and the
    parameters of an error model, which is `k` of the information criteria.
    """
    return sum(leaf.size for leaf in jax.tree.leaves(eqx.filter(model, is_trainable)))
