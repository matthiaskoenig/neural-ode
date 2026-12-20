"""The repetition of the best trial of a study over seeds: is a difference real?

During the tuning one seed decides a trial. Before a difference is acted on, the best trial is run
again with other seeds; the spread of those runs is the noise which the difference has to exceed.
The result is a statement about a configuration, not a number to report: the final numbers come
from new runs of the frozen configuration.
"""

import json
from pathlib import Path

import numpy as np

from hybridode.data.config import read_data_config
from hybridode.data.io import dataset
from hybridode.setup.config import override_learning_config, read_learning_config
from hybridode.setup.runs import new_run, update_record
from hybridode.tuning.space import read_tuning_config
from hybridode.tuning.study import best_trial, read_study, run_trial


def repeat(directory: Path, n_seeds: int = 5, trial: int | None = None) -> dict:
    """Runs a trial of a study again with the seeds `0` to `n_seeds - 1` and writes `repeat-<trial>.json`.

    The runs are in `repeat-<trial>/seed-<seed>`, with the configuration of the trial and the time
    limit of the study; only the seed of the initial weights and the batches is another.

    Args:
        directory: The study.
        n_seeds: Number of runs.
        trial: The trial, by default the best one of the study.

    Returns:
        The `trial`, the `seeds`, one entry per run (as in the study), and the `select_loss` of
        the runs which finished: `n`, `mean`, `std` (of the sample), `min` and `max`; `study_value`
        is the selection loss of the trial in the study, which was a single seed.

    Raises:
        ValueError: No trial of the study finished and none is named.
    """
    study = read_study(directory)
    chosen = best_trial(study) if trial is None else study["trials"][trial]
    if chosen is None:
        raise ValueError("no trial of the study finished")
    index = chosen["trial"]
    data = read_data_config(directory / f"trial-{index:03d}" / "data.toml")
    base = read_learning_config(directory / f"trial-{index:03d}" / "network.toml")
    time_limit = read_tuning_config(directory / "tuning.toml").time_limit
    panel = dataset(data)
    runs = []
    for seed in range(n_seeds):
        learning = override_learning_config(base, {"training.seed": seed})
        run = new_run(
            data,
            learning,
            study["variant"],
            study["output"],
            directory / f"repeat-{index:03d}" / f"seed-{seed}",
        )
        update_record(run, study=study["name"], trial=index, repeat_seed=seed)
        entry = run_trial(run, data, learning, panel, study["variant"], study["output"], time_limit)
        runs.append({"seed": seed} | entry)
    losses = np.array([run["select_loss"] for run in runs if run["status"] == "ok"])
    result = {
        "trial": index,
        "seeds": list(range(n_seeds)),
        "runs": runs,
        "select_loss": {
            "n": len(losses),
            "mean": float(losses.mean()) if len(losses) else None,
            "std": float(losses.std(ddof=1)) if len(losses) > 1 else None,
            "min": float(losses.min()) if len(losses) else None,
            "max": float(losses.max()) if len(losses) else None,
        },
        "study_value": chosen.get("select_loss"),
    }
    (directory / f"repeat-{index:03d}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
