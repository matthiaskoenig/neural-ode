"""The checks of a surrogate against the mechanistic model it approximates: its speed and its physics.

A surrogate (B to E) is only worth having if it is faster than the mechanistic simulation it replaces, and
only usable where it does not break what the mechanistic model cannot break. `05-evaluation.md` 3.2 asks for
the time of a prediction per patient next to that of the mechanistic model on the same device and batch,
and for the share of predictions which are physically impossible: a negative concentration, a drug before
the dose, a cumulative amount which falls, and an amount which does not add up to the dose (the mass
balance, for data files which state one in `[balance]`). Zero violations is a result; a count above zero
limits where the surrogate can be trusted.
"""

from dataclasses import dataclass

import jax
import numpy as np
from sbml2jax.model import JaxModel

from hybridode.data.config import Balance
from hybridode.data.dataset import SyntheticData
from hybridode.evaluation.protocol import Protocol
from hybridode.evaluation.solver_checks import predict_seconds_per_patient


@dataclass(frozen=True)
class Violation:
    """One patient who breaks one rule.

    Attributes:
        row: The patient, a row of the synthetic data.
        kind: `mass_balance`, `negative`, `before_dose` or `decrease`.
        observable: The observable which breaks it, `None` for the mass balance (which holds for all).
        size: How badly: the relative error of the balance, or the number of times the floor.
    """

    row: int
    kind: str
    observable: str | None
    size: float


@dataclass(frozen=True)
class BalanceTerms:
    """The mass balance of the patients of synthetic data: `sum_k weight[k] * y[k](t) = total`.

    Attributes:
        columns: The columns of the observables in the synthetic data.
        weights: The coefficient of each term for each patient, `(n_subjects, n_terms)`.
        total: The amount which the sum keeps, for each patient.
    """

    columns: tuple[int, ...]
    weights: np.ndarray
    total: np.ndarray

    def amount(self, y: np.ndarray) -> np.ndarray:
        """The weighted sum of the observables `y` `(n_subjects, n_times, n_observables)`, over the times."""
        return np.einsum("nk,ntk->nt", self.weights, y[..., list(self.columns)])


def balance_terms(
    balance: Balance | None, part: SyntheticData, model: JaxModel | None
) -> BalanceTerms | None:
    """The terms of the mass balance for the patients of synthetic data, or `None` where it does not apply.

    It does not apply without a `[balance]`, where a term is not among the measured observables (a
    projection which leaves out an amount), where the initial value is not an input of the synthetic data, or
    where a coefficient is neither an input of the synthetic data nor an input of the model file.
    """
    if balance is None or balance.total not in part.x_names:
        return None
    if any(name not in part.y_names for name in balance.terms):
        return None
    columns, weights = [], []
    for name, coefficient in balance.terms.items():
        columns.append(part.y_names.index(name))
        if isinstance(coefficient, str):
            if coefficient in part.x_names:
                weights.append(part.x[:, part.x_names.index(coefficient)])
            elif model is not None and coefficient in model.module.INPUTS:
                weights.append(np.full(len(part.x), float(model.p[model.module.INPUTS.index(coefficient)])))
            else:
                return None
        else:
            weights.append(np.full(len(part.x), coefficient))
    return BalanceTerms(
        tuple(columns), np.stack(weights, axis=1), part.x[:, part.x_names.index(balance.total)]
    )


def mass_balance(
    prediction: np.ndarray, part: SyntheticData, terms: BalanceTerms | None, tolerance: float
) -> dict:
    """How far the predictions are from the mass balance, as a share of the amount it keeps.

    Args:
        prediction: Predictions of the shape of `part.y`.
        part: The patients.
        terms: The balance of the patients (`balance_terms`), or `None` where it does not apply.
        tolerance: A patient violates the balance if at some time the sum differs from the total by more
            than this share of it.

    Returns:
        `applicable`, and if it is: `tolerance`, `share` (of the patients who violate it), `max_relative`
        (the largest deviation of any patient and time, relative to the amount) and `truth_max_relative`,
        the same for the truth, which is how a wrong balance in the data file shows.
    """
    if terms is None:
        return {"applicable": False}
    relative = np.abs(terms.amount(prediction) - terms.total[:, None]) / terms.total[:, None]
    truth = np.abs(terms.amount(part.y_clean) - terms.total[:, None]) / terms.total[:, None]
    return {
        "applicable": True,
        "tolerance": tolerance,
        "share": float(np.mean(relative.max(axis=1) > tolerance)),
        "max_relative": float(relative.max()),
        "truth_max_relative": float(truth.max()),
    }


def violations(
    prediction: np.ndarray,
    part: SyntheticData,
    floors: np.ndarray,
    cumulative: tuple[str, ...],
    terms: BalanceTerms | None,
    tolerance: float,
) -> list[Violation]:
    """Every patient who breaks a rule, the worst first, with the rule and the observable.

    The rules are those of the structure checks (a negative value of an observable which never is, a
    prediction above the floor at the time of the dose where the truth is below it for every patient, a
    cumulative amount which falls by more than the floor) and the mass balance.
    """
    found = []
    if terms is not None:
        relative = np.abs(terms.amount(prediction) - terms.total[:, None]) / terms.total[:, None]
        found += [
            Violation(int(row), "mass_balance", None, float(relative[row].max()))
            for row in np.flatnonzero(relative.max(axis=1) > tolerance)
        ]
    for k, name in enumerate(part.y_names):
        floor = max(float(floors[k]), 1e-12)
        predicted = prediction[..., k]
        if part.y_clean[..., k].min() >= 0:
            for row in np.flatnonzero((predicted < 0).any(axis=1)):
                found.append(Violation(int(row), "negative", name, float(-predicted[row].min() / floor)))
        if np.all(part.y_clean[:, 0, k] <= floor):
            for row in np.flatnonzero(predicted[:, 0] > floor):
                found.append(Violation(int(row), "before_dose", name, float(predicted[row, 0] / floor)))
        if name in cumulative:
            fall = -np.diff(predicted, axis=-1).min(axis=-1)
            for row in np.flatnonzero(fall > floor):
                found.append(Violation(int(row), "decrease", name, float(fall[row] / floor)))
    # the balance is compared as a share, the others in units of the floor: rank within each kind first
    return sorted(found, key=lambda v: (v.kind != "mass_balance", -v.size))


def speed(network, mechanistic, part: SyntheticData, protocol: Protocol) -> dict:
    """The time of a prediction per patient of the surrogate and of the mechanistic model, and the ratio.

    Both are timed after their compilation, on the same device, for the same patients, the shortest of
    the repeats of the protocol. The mechanistic model has the values of the data file: how fast the
    ODE is solved does not depend on the fitted values.

    Returns:
        `device`, `patients`, `seconds_per_patient` of the surrogate, `mechanistic_seconds_per_patient`
        and `speedup`, the mechanistic time over the time of the surrogate.
    """
    repeats = protocol.surrogates.speed_repeats
    ours = predict_seconds_per_patient(network, part, repeats)
    theirs = predict_seconds_per_patient(mechanistic, part, repeats)
    return {
        "device": jax.devices()[0].platform,
        "patients": len(part.x),
        "seconds_per_patient": ours,
        "mechanistic_seconds_per_patient": theirs,
        "speedup": theirs / ours,
    }
