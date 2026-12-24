"""The deep ensemble over the fresh seeds: the spread of the models of one variant as parameter uncertainty.

`05-evaluation.md` 4 makes the ensemble of the `R` models trained from the fresh seeds of the protocol the
default uncertainty estimate of a network. Its members share the data, the split and the configuration of
the network; only the seed of the weights and of the batches differs. The ensemble predicts the mean of
its members, and the spread of the members is the parameter uncertainty: the predictive variance is that of
the error model fitted to the ensemble mean plus the variance of the members. The spread of an ensemble
is not a Bayesian posterior. The final runs of a report are the members; the report evaluates them
(`reporting.summary_report.write_report`).
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.dataset import TEST, TRAIN
from hybridode.evaluation.evaluate import load_run
from hybridode.evaluation.information import fit_error_model
from hybridode.evaluation.protocol import Protocol, read_protocol
from hybridode.evaluation.uncertainty import plot_interval_calibration, predictive_sources, score_sources


def evaluate_ensemble(
    directories: list[Path], protocol: Protocol | None = None, figure: Path | None = None
) -> dict:
    """Scores the intervals of the ensemble of trained runs on the test patients.

    Args:
        directories: The runs, at least two, of one variant on one dataset, each evaluated before
            (`evaluate`).
        protocol: The nominal levels of the intervals; by default the file of the repository.
        figure: The file of the calibration of the intervals (`interval_calibration.png` of a run, with the
            two sources of the ensemble); `None` draws none.

    Returns:
        `members` (the directories), `seeds` (their training seeds), `variant` and `uncertainty` (the
        scores of the intervals by source, `uncertainty.score_sources`: NLL, CRPS, coverage and mean width).

    Raises:
        ValueError: Fewer than two runs, runs of different variants or datasets, or a run which was not
            evaluated.
    """
    protocol = read_protocol() if protocol is None else protocol
    if len(directories) < 2:
        raise ValueError("an ensemble needs at least two runs")
    records = [json.loads((directory / "run.json").read_text()) for directory in directories]
    if len({(record["variant"], record["dataset"]) for record in records}) != 1:
        raise ValueError("the runs of an ensemble must be of one variant and one dataset")
    metrics = [json.loads((directory / "metrics.json").read_text()) for directory in directories]
    if any(TEST not in entry for entry in metrics):
        raise ValueError("every run of an ensemble must be evaluated first (hybridode evaluate)")
    data, _, synthetic, _ = load_run(directories[0])
    parts = {name: synthetic.subset(name) for name in (TRAIN, TEST)}
    times = jnp.asarray(synthetic.times)
    predictions = {name: [] for name in parts}
    for directory in directories:
        _, _, _, network = load_run(directory)
        predict = jax.jit(lambda t, x, network=network: network.predict(t, x))
        for name, part in parts.items():
            predictions[name].append(np.asarray(predict(times, jnp.asarray(part.x))))
    mean = {name: np.mean(values, axis=0) for name, values in predictions.items()}
    spread = np.var(predictions[TEST], axis=0, ddof=1)
    additive, proportional = fit_error_model(mean[TRAIN], parts[TRAIN])
    sources = predictive_sources(mean[TEST], spread, additive, proportional)
    if figure is not None:
        plot_interval_calibration(
            figure,
            sources,
            parts[TEST],
            f"{data.name}, {records[0]['variant']}: ensemble of {len(directories)} seeds",
        )
    return {
        "members": [str(directory) for directory in directories],
        "seeds": [record["training_seed"] for record in records],
        "variant": records[0]["variant"],
        "uncertainty": score_sources(sources, parts[TEST], protocol),
    }
