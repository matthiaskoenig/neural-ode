"""The loss which the training minimizes."""

import jax

from hybridode.mlcore.loss import gaussian_nll, mean_squared_error
from hybridode.variants.simple_nn_surrogate import SimpleNNSurrogate


def loss(
    model: SimpleNNSurrogate,
    times: jax.Array,
    x: jax.Array,
    y: jax.Array,
    mask: jax.Array,
    kind: str = "nll",
) -> jax.Array:
    """The loss of the measurements `y` of the patients `x`.

    `nll` is the negative log-likelihood under the error model, which is
    trained with the network; `mse` the mean squared error in units of the
    scale of each observable, which leaves the error model as it is.
    """
    prediction = model.network.predict(times, x)
    if kind == "mse":
        return mean_squared_error(prediction, y, model.network.scale_out.scale, mask)
    return gaussian_nll(prediction, y, model.error.sigma(prediction), mask)
