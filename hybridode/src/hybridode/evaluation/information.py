"""The likelihood of the data under a common error model, and the criteria which are built on it.

AIC and BIC are reported for every model and never used to choose one. For them to be comparable,
every run gets the same kind of error model, `sigma = additive + proportional * |prediction|` per
observable, fitted afterwards to the training residuals with the predictions held fixed; whatever loss
the network was trained with, the likelihood is then the same function of the predictions.
"""

import numpy as np
from scipy.optimize import minimize

from hybridode.data.dataset import SyntheticData
from hybridode.setup.blocks.metrics import HALF_LOG_2PI


def sigma_of(prediction: np.ndarray, additive: np.ndarray, proportional: np.ndarray) -> np.ndarray:
    """The standard deviation of the measurements of predictions `(..., n_observables)`."""
    return additive + proportional * np.abs(prediction)


def nll_terms(residual: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """The negative log-density of Gaussian measurements, one term per measurement, with its constant."""
    return np.log(sigma) + 0.5 * (residual / sigma) ** 2 + HALF_LOG_2PI


def fit_error_model(prediction: np.ndarray, synthetic: SyntheticData) -> tuple[np.ndarray, np.ndarray]:
    """The additive and proportional part of every observable which fit the measurements best.

    Maximum likelihood on the measurements which exist, with the predictions fixed.

    Args:
        prediction: Predictions of the shape of `synthetic.y`; pass the training patients, because the
            criteria are defined over the data of the fit.
        synthetic: The patients.

    Returns:
        `(additive, proportional)`, each `(n_observables,)`.
    """
    additive, proportional = [], []
    for k in range(len(synthetic.y_names)):
        mask = synthetic.mask[..., k]
        predicted, residual = prediction[..., k][mask], (synthetic.y[..., k] - prediction[..., k])[mask]

        def cost(theta: np.ndarray, predicted=predicted, residual=residual) -> float:
            return float(np.sum(nll_terms(residual, np.exp(theta[0]) + np.exp(theta[1]) * np.abs(predicted))))

        start = np.log([max(float(residual.std()), 1e-12), 0.05])
        fitted = minimize(cost, start, method="L-BFGS-B", bounds=[(-30.0, 10.0), (-30.0, 5.0)])
        additive.append(np.exp(fitted.x[0]))
        proportional.append(np.exp(fitted.x[1]))
    return np.asarray(additive), np.asarray(proportional)


def mean_nll(
    prediction: np.ndarray, synthetic: SyntheticData, additive: np.ndarray, proportional: np.ndarray
) -> dict[str, float]:
    """The mean negative log-likelihood per measurement, over all observables (`all`) and per observable."""
    sigma = sigma_of(prediction, additive, proportional)
    terms = nll_terms(synthetic.y - prediction, sigma)
    result = {
        name: float(np.mean(terms[..., k][synthetic.mask[..., k]]))
        for k, name in enumerate(synthetic.y_names)
    }
    return {"all": float(np.mean(terms[synthetic.mask])), **result}


def information_criteria(
    prediction: np.ndarray,
    synthetic: SyntheticData,
    additive: np.ndarray,
    proportional: np.ndarray,
    n_weights: int,
    sd: np.ndarray | None = None,
) -> dict[str, float]:
    """AIC and BIC of a model on its training patients, in the three versions of the protocol.

    The versions need not agree, and they are all reported. `aic` and `bic` (`AIC_nll`) use the likelihood
    under the error model fitted to the residuals; their parameter count `k` is the trainable weights plus
    the two parameters of the error model of every observable, whatever the loss was. `aic_fit` and
    `bic_fit` are the formula of the published fit, `n ln(MSE) + 2 k` and `n ln(MSE) + k ln(n)`, with `k` the
    trainable weights. `aic_sd` and `bic_sd` are the common formula, the squared residuals over the known
    standard deviation `sd` of the measurements plus `2 k` or `k ln(n)` with the same `k`, without the
    constant which every model has alike; they need `sd`, are taken over the measurements which have one
    (above zero) and are `nan` where none has, as in the regime without noise. The number of data points
    `n_fit` is the number of measurements; the points of one curve are strongly correlated, so it
    overstates the information in the data and the BIC penalty with it. The effective number lies between
    `n_subjects` and `n_fit`.

    Returns:
        `log_likelihood`, `k`, `n_fit`, `n_subjects`, `aic` and `bic`, `aic_fit` and `bic_fit`, and with
        `sd` `aic_sd` and `bic_sd`.
    """
    sigma = sigma_of(prediction, additive, proportional)
    log_likelihood = -float(np.sum(nll_terms(synthetic.y - prediction, sigma)[synthetic.mask]))
    k, n_fit = n_weights + 2 * len(synthetic.y_names), int(synthetic.mask.sum())
    residual = (synthetic.y - prediction)[synthetic.mask]
    with np.errstate(divide="ignore"):
        log_mse = float(np.log(np.mean(residual**2)))
    result = {
        "log_likelihood": log_likelihood,
        "k": k,
        "n_fit": n_fit,
        "n_subjects": len(synthetic.x),
        "aic": 2 * k - 2 * log_likelihood,
        "bic": k * float(np.log(n_fit)) - 2 * log_likelihood,
        "aic_fit": n_fit * log_mse + 2 * n_weights,
        "bic_fit": n_fit * log_mse + n_weights * float(np.log(n_fit)),
    }
    if sd is not None:
        known = sd[synthetic.mask] > 0
        chi2 = (
            float(np.sum((residual[known] / sd[synthetic.mask][known]) ** 2)) if known.any() else float("nan")
        )
        n_known = int(known.sum())
        result |= {
            "aic_sd": chi2 + 2 * n_weights,
            "bic_sd": chi2 + n_weights * float(np.log(n_known)) if n_known else float("nan"),
        }
    return result
