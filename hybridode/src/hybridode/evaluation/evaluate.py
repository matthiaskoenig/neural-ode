"""The evaluation of a run: metrics and figures from its saved weights."""

import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hybridode.evaluation.metrics import panel_metrics
from hybridode.evaluation.plots import (
    MANY_TIMES,
    plot_fits,
    plot_learning,
    plot_parity,
    spread_subjects,
)
from hybridode.training.load import load


def evaluate(directory: Path) -> dict:
    """Writes `metrics.json` and the figures of a run from its saved weights.

    Returns:
        The metrics: errors per observable on the training and the validation
        patients, and the trained error model next to the one of the data.
    """
    data, learning, panel, model = load(directory)
    predict = jax.jit(lambda times, x: model.network.predict(times, x))
    times = jnp.asarray(panel.times)
    metrics: dict = {"observables": {}, "error_model": {}}
    for name, part in (("train", panel.subset(train=True)), ("valid", panel.subset(train=False))):
        prediction = np.asarray(predict(times, jnp.asarray(part.x)))
        metrics["observables"][name] = panel_metrics(prediction, part)
        metrics[f"n_{name}"] = len(part.x)
    for k, (name, observable) in enumerate(data.observables.items()):
        metrics["error_model"][name] = {
            "proportional": float(model.error.proportional[k]),
            "proportional_data": observable.proportional,
            "additive": float(model.error.additive[k]),
            "additive_data": observable.additive,
        }
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    valid = panel.subset(train=False)
    rows = spread_subjects(valid, 4)
    # the grid form has no values between its times: it is drawn on them, with markers if they are few
    on_grid = model.network.output == "grid"
    n_shown = max(201, len(panel.times))
    shown = panel.times if on_grid else np.linspace(panel.times[0], panel.times[-1], n_shown)
    title = f"{data.name}, {learning.name}, {model.network.output}: validation patients"
    plot_fits(
        directory / "fits.png",
        valid,
        rows,
        shown,
        np.asarray(predict(jnp.asarray(shown), jnp.asarray(valid.x[rows]))),
        title,
        markers=on_grid and len(panel.times) <= MANY_TIMES,
    )
    plot_parity(
        directory / "parity.png",
        valid,
        np.asarray(predict(times, jnp.asarray(valid.x))),
        f"{title}, all sampling times",
    )
    log_path = directory / "log.csv"
    if log_path.is_file():
        with log_path.open(newline="") as file:
            log = [
                {
                    "step": int(row["step"]),
                    "phase": row["phase"],
                    "train": float(row["train"]),
                    "valid": float(row["valid"]),
                }
                for row in csv.DictReader(file)
            ]
        plot_learning(directory / "learning.png", log, f"{data.name}, {learning.name}: training")
    return metrics
