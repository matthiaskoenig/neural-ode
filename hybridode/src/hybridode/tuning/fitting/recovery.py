"""The recovery of the parameters of simulated data by the fit of variant A, and its parameter covariance.

The generating values are known where the data are simulated. The fit keeps what the evaluation of the
recovery (`evaluation/recovery.py`, `05-evaluation.md` 2.4) needs: the estimates with their Fisher intervals
and the parameters of every start of the multistart; the measures and the fold they are counted with are
the evaluation's.

The reference of a fitted parameter is its value in the model: a parameter which the fit adjusts is the same
for every patient (`vary_parameters = false`, or a parameter without a distribution). The covariance of the
parameters of each stage, from the Fisher information, is what the propagation of the parameter uncertainty
into the predictions draws from.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sbml2jax.model import JaxModel

from hybridode.data.config import DataConfig
from hybridode.tuning.fitting.identifiability import fisher_covariance, fisher_table, recovery_table


def reference_values(data: DataConfig, model: JaxModel) -> dict[str, float]:
    """The value of every fitted parameter which the fit should find: its value in the model."""
    return {name: float(model.p[model.module.INPUTS.index(name)]) for name in data.fit_parameters}


def recovery_material(fits: list[SimpleNamespace], reference: dict[str, float]) -> dict:
    """What the evaluation of the recovery needs from the fit: the estimates and the starts.

    The fold which a start may differ from the reference by is a number of the evaluation protocol, so it is
    not applied here (`evaluation.recovery.recovery`).

    Args:
        fits: The fitted stages (`strategy.fit_stages`).
        reference: The values to find, by parameter (`reference_values`).

    Returns:
        The `parameters` (estimate, Fisher interval and reference of each, `identifiability.recovery_table`)
        and, by stage name, the parameters of every `starts` of the multistart with the `reference` values.
    """
    rows, stages = [], {}
    for stage_fit in fits:
        truth = np.asarray([reference[name] for name in stage_fit.objective.names])
        rows += recovery_table(
            stage_fit.objective, stage_fit.best, truth, fisher_table(stage_fit.objective, stage_fit.best)
        )
        stages[stage_fit.stage.name] = {
            "starts": [np.asarray(run.theta).tolist() for run in stage_fit.result.runs],
            "reference": truth.tolist(),
        }
    return {"parameters": rows, "stages": stages}


def write_covariance(path: Path, fits: list[SimpleNamespace]) -> None:
    """Writes the covariance of the parameter vector of every stage, which the propagation reads.

    The vector is that of the optimizer: log10 of a logarithmic parameter, the value of the others.
    """
    content = {}
    for stage_fit in fits:
        objective = stage_fit.objective
        content[stage_fit.stage.name] = {
            "names": list(objective.names),
            "log": [bool(flag) for flag in objective.log],
            "u": np.asarray(objective.to_u(np.asarray(stage_fit.best, dtype=float))).tolist(),
            "covariance": fisher_covariance(objective, stage_fit.best).tolist(),
        }
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
