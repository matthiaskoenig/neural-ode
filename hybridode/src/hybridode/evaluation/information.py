"""The likelihood of the data under a common error model, and the criteria which are built on it.

AIC and BIC are reported for every model and never used to choose one. For them to be comparable,
every run gets the same kind of error model, `sigma = additive + proportional * |prediction|` per
observable, fitted afterwards to the training residuals with the predictions held fixed; whatever loss
the network was trained with, the likelihood is then the same function of the predictions.
"""

import numpy as np
from scipy.optimize import minimize

from hybridode.data.dataset import Panel


def sigma_of(prediction: np.ndarray, additive: np.ndarray, proportional: np.ndarray) -> np.ndarray:
    """The standard deviation of the measurements of predictions `(..., n_observables)`."""
    return additive + proportional * np.abs(prediction)


def _terms(residual: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """The negative log-density of Gaussian measurements, one term per measurement."""
    return np.log(sigma) + 0.5 * (residual / sigma) ** 2 + 0.5 * np.log(2 * np.pi)


def fit_error_model(prediction: np.ndarray, panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """The additive and proportional part of every observable which fit the measurements best.

    Maximum likelihood on the measurements which exist, with the predictions fixed.

    Args:
        prediction: Predictions of the shape of `panel.y`; pass the training patients, because the
            criteria are defined over the data of the fit.
        panel: The patients.

    Returns:
        `(additive, proportional)`, each `(n_observables,)`.
    """
    additive, proportional = [], []
    for k in range(len(panel.y_names)):
        mask = panel.mask[..., k]
        predicted, residual = prediction[..., k][mask], (panel.y[..., k] - prediction[..., k])[mask]

        def cost(theta: np.ndarray, predicted=predicted, residual=residual) -> float:
            return float(np.sum(_terms(residual, np.exp(theta[0]) + np.exp(theta[1]) * np.abs(predicted))))

        start = np.log([max(float(residual.std()), 1e-12), 0.05])
        fitted = minimize(cost, start, method="L-BFGS-B", bounds=[(-30.0, 10.0), (-30.0, 5.0)])
        additive.append(np.exp(fitted.x[0]))
        proportional.append(np.exp(fitted.x[1]))
    return np.asarray(additive), np.asarray(proportional)


def mean_nll(
    prediction: np.ndarray, panel: Panel, additive: np.ndarray, proportional: np.ndarray
) -> dict[str, float]:
    """The mean negative log-likelihood per measurement, over all observables (`all`) and per observable."""
    sigma = sigma_of(prediction, additive, proportional)
    terms = _terms(panel.y - prediction, sigma)
    result = {name: float(np.mean(terms[..., k][panel.mask[..., k]])) for k, name in enumerate(panel.y_names)}
    return {"all": float(np.mean(terms[panel.mask])), **result}


def information_criteria(
    prediction: np.ndarray, panel: Panel, additive: np.ndarray, proportional: np.ndarray, n_weights: int
) -> dict[str, float]:
    """AIC and BIC of a model on its training patients.

    The number of parameters `k` is the trainable weights plus the two parameters of the error model
    of every observable, whatever the loss was. The number of data points `n_fit` is the number of
    measurements; the points of one curve are strongly correlated, so it overstates the information in the
    data and the BIC penalty with it. The effective number lies between `n_subjects` and `n_fit`.

    Returns:
        `log_likelihood`, `k`, `n_fit`, `n_subjects`, `aic` and `bic`.
    """
    sigma = sigma_of(prediction, additive, proportional)
    log_likelihood = -float(np.sum(_terms(panel.y - prediction, sigma)[panel.mask]))
    k, n_fit = n_weights + 2 * len(panel.y_names), int(panel.mask.sum())
    return {
        "log_likelihood": log_likelihood,
        "k": k,
        "n_fit": n_fit,
        "n_subjects": len(panel.x),
        "aic": 2 * k - 2 * log_likelihood,
        "bic": k * float(np.log(n_fit)) - 2 * log_likelihood,
    }
