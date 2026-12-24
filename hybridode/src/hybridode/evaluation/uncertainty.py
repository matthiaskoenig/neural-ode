"""Predictive intervals and their scores, with the source of the uncertainty they state.

`05-evaluation.md` 4 separates the sources of the uncertainty of a prediction: the measurement (the noise
of the data, which a fitted error model captures), the parameters (the finite sample, which the spread of
the fits of the same data captures) and the model structure (which no single-model method captures). Every
interval here says which of them it holds. A predictive distribution is a Gaussian around the prediction,
with the variance of the error model alone (source `measurement`), or with the spread of the members added
(`measurement + parameter`): the members are the models of a deep ensemble over the fresh seeds (B to E)
or the draws from the Fisher covariance of the fitted mechanistic model (A). The spread of an ensemble is
no Bayesian posterior.

Three scores go together: the negative log-likelihood of the held-out measurements, the coverage of the
central intervals paired with their mean width (coverage alone is won by wide intervals), and the
continuous ranked probability score, which for a Gaussian has a closed form and reduces to the absolute
error where the spread is zero.
"""

import json
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from matplotlib.figure import Figure
from sbml2jax.model import JaxModel
from scipy.stats import norm

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.figures import COLORS, LINE_STYLES
from hybridode.evaluation.information import nll_terms, sigma_of
from hybridode.evaluation.protocol import Protocol
from hybridode.setup.blocks.plotting import INK, MUTED, save_figure, style_axis
from hybridode.setup.io.runs import COVARIANCE_FILE
from hybridode.setup.variants.a_mechanistic import MechanisticModel

#: the sources of the uncertainty which an interval states
MEASUREMENT = "measurement"
MEASUREMENT_PARAMETER = "measurement + parameter"
#: the spread below which a Gaussian is a point
TINY = 1e-12


def crps_gaussian(mean: np.ndarray, sd: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The continuous ranked probability score of Gaussians `N(mean, sd^2)` for the observations `y`.

    `sd * (z (2 Phi(z) - 1) + 2 phi(z) - 1 / sqrt(pi))` with `z = (y - mean) / sd`; the absolute error where
    `sd` is zero.
    """
    sd = np.maximum(sd, TINY)
    z = (y - mean) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def interval_scores(mean: np.ndarray, sd: np.ndarray, part: SyntheticData, levels: tuple[float, ...]) -> dict:
    """The negative log-likelihood, the CRPS, and the coverage with the mean width of central intervals.

    Args:
        mean: The predicted mean, of the shape of `part.y`.
        sd: The predictive standard deviation of every measurement, of its shape.
        part: The patients whose measurements are scored; only the measurements which exist count.
        levels: The nominal probabilities of the central intervals.

    Returns:
        The scores of every observable in `observables` and over all measurements in `pooled`: `nll` and
        `crps`, and per level (the key is the level) the empirical coverage `coverage` and the mean
        width `width`, in the unit of the observable.
    """
    sd = np.maximum(sd, TINY)
    half = {level: norm.ppf(0.5 + level / 2) for level in levels}

    def score(selected: np.ndarray, y: np.ndarray, m: np.ndarray, s: np.ndarray) -> dict:
        inside = {level: np.abs(y - m) <= half[level] * s for level in levels}
        return {
            "nll": float(np.mean(nll_terms(y - m, s))),
            "crps": float(np.mean(crps_gaussian(m, s, y))),
            "coverage": {f"{level:g}": float(np.mean(inside[level])) for level in levels},
            "width": {f"{level:g}": float(np.mean(2 * half[level] * s)) for level in levels},
            "n": int(selected.sum()),
        }

    observables = {
        name: score(
            part.mask[..., k],
            part.y[..., k][part.mask[..., k]],
            mean[..., k][part.mask[..., k]],
            sd[..., k][part.mask[..., k]],
        )
        for k, name in enumerate(part.y_names)
    }
    pooled = score(part.mask, part.y[part.mask], mean[part.mask], sd[part.mask])
    return {"observables": observables, "pooled": pooled}


def predictive_sources(
    mean: np.ndarray,
    spread: np.ndarray | None,
    additive: np.ndarray,
    proportional: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The predictive Gaussians of a prediction: by the error model alone, and with the spread of the members.

    Args:
        mean: The prediction (of an ensemble: the mean of its members).
        spread: The variance of the members' predictions around it, or `None` for a single model.
        additive: The additive part of the error model fitted to the training patients.
        proportional: Its proportional part.

    Returns:
        `{source: (mean, sd)}`: `measurement` always, `measurement + parameter` where there is a spread.
    """
    sigma = sigma_of(mean, additive, proportional)
    sources = {MEASUREMENT: (mean, sigma)}
    if spread is not None:
        sources[MEASUREMENT_PARAMETER] = (mean, np.sqrt(sigma**2 + spread))
    return sources


def score_sources(
    sources: dict[str, tuple[np.ndarray, np.ndarray]], part: SyntheticData, protocol: Protocol
) -> dict[str, dict]:
    """The scores (`interval_scores`) of every source, at the nominal levels of the protocol."""
    levels = protocol.uncertainty.nominal_levels
    return {name: interval_scores(mean, sd, part, levels) for name, (mean, sd) in sources.items()}


def parameter_members(
    directory: Path,
    data: DataConfig,
    model: MechanisticModel,
    synthetic: SyntheticData,
    x: np.ndarray,
    protocol: Protocol,
) -> np.ndarray:
    """The predictions of parameter vectors drawn from the Fisher covariance of the fit of A.

    The vector of each stage is drawn on the scale of the optimizer (log10 of a logarithmic parameter)
    from a Gaussian around the estimate with the covariance of the Fisher information, independently
    between the stages (a later stage is conditional on the estimates of the earlier ones), and kept inside
    the bounds of the fit.

    Args:
        directory: The run of A, with its `fisher_covariance.json`.
        data: The data configuration, with the bounds of the fitted parameters.
        model: The fitted model.
        synthetic: The synthetic data (for the column names of the model).
        x: The inputs of the patients to predict.
        protocol: The number of draws and their seed.

    Returns:
        `(draws, n_subjects, n_times, n_observables)`.
    """
    stages = json.loads((directory / COVARIANCE_FILE).read_text())
    rng = np.random.default_rng(protocol.uncertainty.draw_seed)
    drawn: list[dict[str, float]] = [{} for _ in range(protocol.uncertainty.parameter_draws)]
    for stage in stages.values():
        sample = rng.multivariate_normal(
            stage["u"], np.asarray(stage["covariance"]), size=len(drawn), method="eigh", check_valid="ignore"
        )
        for k, name in enumerate(stage["names"]):
            bounds = data.fit_parameters[name]
            values = 10.0 ** sample[:, k] if stage["log"][k] else sample[:, k]
            for entry, value in zip(drawn, np.clip(values, bounds.lower, bounds.upper), strict=True):
                entry[name] = float(value)
    times = jnp.asarray(synthetic.times)
    inputs = jnp.asarray(x)
    predict = eqx.filter_jit(lambda m: m.predict(times, inputs))
    generator = JaxModel(p=model.p, module=model.module)
    members = []
    for estimates in drawn:
        member = MechanisticModel.create(data, synthetic, estimates, generator)
        members.append(np.asarray(predict(member)))
    return np.stack(members)


def plot_interval_calibration(
    path: Path,
    sources: dict[str, tuple[np.ndarray, np.ndarray]],
    part: SyntheticData,
    title: str,
    steps: int = 20,
) -> dict[str, float]:
    """The share of the measurements inside the central interval against its probability, per source.

    All measurements of all observables are pooled, so a line is one source of uncertainty. A line on the
    diagonal means the intervals are as wide as the data demand; above it they are too wide, below it too
    narrow. Intervals which state only the measurement noise lie below it where the model is wrong, and
    the parameter uncertainty is what moves them up.

    Returns:
        The mean absolute distance from the diagonal of every source.
    """
    nominal = np.linspace(0.05, 0.99, steps)
    z = norm.ppf(0.5 + nominal / 2)
    figure = Figure(figsize=(4.2, 4.2), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1.0)
    distance = {}
    for k, (name, (mean, sd)) in enumerate(sources.items()):
        ratio = np.abs(part.y[part.mask] - mean[part.mask]) / np.maximum(sd[part.mask], TINY)
        empirical = np.asarray([np.mean(ratio <= level) for level in z])
        axis.plot(
            nominal,
            empirical,
            color=COLORS[k % len(COLORS)],
            linestyle=LINE_STYLES[k % len(LINE_STYLES)],
            linewidth=1.6,
            label=name,
        )
        distance[name] = float(np.mean(np.abs(empirical - nominal)))
    axis.set_xlabel("probability of the interval", fontsize=8, color=INK)
    axis.set_ylabel("share of the measurements inside", fontsize=8, color=INK)
    axis.set_aspect("equal")
    axis.legend(
        fontsize=7, frameon=False, labelcolor=INK, title="source of the uncertainty", title_fontsize=7
    )
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    save_figure(figure, path)
    return distance
