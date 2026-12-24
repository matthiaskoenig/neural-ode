"""The recovery of the generating parameters by the fit of variant A (`05-evaluation.md` 2.4).

Three numbers say how well the fit found the values which generated the simulated data: the summed squared
error of the logarithms `e_kappa = sum (ln estimate - ln reference)^2`, the share of the Fisher intervals
which contain the reference, and the recovery rate `Q = R_ok / R`, the share of the starts of the multistart
whose parameters all lie within a fold of the reference (`[layer3.hybrids] recovery_fold` of the protocol).
The fit keeps the estimates and the starts (`tuning.fitting.recovery.recovery_material`); this counts them.
"""

import numpy as np

from hybridode.setup.blocks.metrics import e_kappa, recovery_rate


def recovery(material: dict, fold: float) -> dict:
    """How well the fit found the reference values.

    Args:
        material: The estimates and the starts of the fit (`recovery_material`, the `recovery` of the
            record of the run).
        fold: A start recovers the parameters if each is within this fold of the reference.

    Returns:
        `e_kappa` (over all fitted parameters), `ci_coverage` (the share of parameters whose Fisher
        interval holds the reference), `q` (the share of all starts of all stages which recover their
        parameters) with `q_by_stage`, `starts`, the `fold` and the table of the `parameters`.
    """
    rows = material["parameters"]
    ok, starts, by_stage = 0, 0, {}
    for name, stage in material["stages"].items():
        recovered, n = recovery_rate(np.asarray(stage["starts"]), np.asarray(stage["reference"]), fold)
        by_stage[name] = recovered / n
        ok, starts = ok + recovered, starts + n
    errors = np.asarray([row["error"] for row in rows])
    inside = [row["ci_lower"] <= row["truth"] <= row["ci_upper"] for row in rows]
    return {
        "e_kappa": e_kappa(errors),
        "ci_coverage": float(np.mean(inside)),
        "q": ok / starts,
        "q_by_stage": by_stage,
        "starts": starts,
        "fold": fold,
        "parameters": rows,
    }
