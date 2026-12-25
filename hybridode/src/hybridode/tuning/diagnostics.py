"""The diagnosis of a run: its errors on the training and validation patients and its learning curve.

It belongs to the choice of the model: the numbers are computed on the patients the choice looks at,
so they are optimistic. The final assessment on the test patients is `hybridode.evaluation`.
"""

import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib.figure import Figure

from hybridode.data.dataset import TRAIN, VALID
from hybridode.data.io import reference_scale
from hybridode.setup.blocks.metrics import prediction_metrics
from hybridode.setup.blocks.plotting import INK, MECHANISTIC, MUTED, NETWORK, save_figure, style_axis
from hybridode.setup.io.load import load

#: what the loss which is trained measures, by name of the loss (`TrainingConfig.loss`)
LOSS_LABELS = {
    "nll": "negative log-likelihood per measurement",
    "mse": "mean squared error of the scaled values",
    "mse_log": "mean squared error of the logarithms",
}


def plot_learning(path: Path, log: list[dict], title: str, loss: str = "nll") -> None:
    """Training and validation loss over the steps; a line marks the start of L-BFGS.

    The axis is named after the loss which was trained (`loss`, `nll` or `mse`).
    """
    figure = Figure(figsize=(5.2, 3.2), layout="constrained")
    axis = figure.subplots()
    style_axis(axis)
    steps = np.asarray([entry["step"] for entry in log])
    axis.plot(
        steps, [entry["train"] for entry in log], color=NETWORK, linewidth=1.8, label="training patients"
    )
    axis.plot(
        steps,
        [entry["valid"] for entry in log],
        color=MECHANISTIC,
        linewidth=1.8,
        label="validation patients",
    )
    lbfgs = [entry["step"] for entry in log if entry["phase"] == "lbfgs"]
    if lbfgs:
        start = max(entry["step"] for entry in log if entry["phase"] == "adam")
        axis.axvline(start, color=MUTED, linewidth=1.0, linestyle=":")
        axis.annotate(
            " L-BFGS", (start, 1.0), xycoords=("data", "axes fraction"), va="top", fontsize=7, color=MUTED
        )
    axis.set_xlabel("step", fontsize=8, color=INK)
    axis.set_ylabel(LOSS_LABELS[loss], fontsize=8, color=INK)
    axis.legend(frameon=False, fontsize=8, labelcolor=INK)
    axis.set_title(title, fontsize=10, color=INK, loc="left")
    save_figure(figure, path)


def _gap(metrics: dict, log: list[dict], step: int | None) -> dict:
    """The validation minus the training error, per observable and in the loss at the chosen step.

    The gap is how much worse the model is on patients it was not fitted to; a large one with
    a low training error points to overfitting, a small one with a high training error to a
    model which cannot fit. It is of the patients the choice looks at, so it is slightly too small.
    """
    train, valid = metrics[TRAIN]["observables"], metrics[VALID]["observables"]
    gap: dict = {
        "nrmse_truth": {name: valid[name]["nrmse_truth"] - train[name]["nrmse_truth"] for name in train}
    }
    rows = [entry for entry in log if entry["step"] == step]
    if rows:
        gap["loss"] = rows[-1]["valid"] - rows[-1]["train"]
    return gap


def diagnose(directory: Path) -> dict:
    """Writes `metrics.json` and `learning.png` of a run from its saved weights.

    Returns:
        The metrics: errors per observable on the training and on the validation patients,
        the gap between the two, and the trained error model next to the one of the data.
    """
    data, learning, synthetic, model = load(directory)
    predict = jax.jit(lambda times, x: model.predictor.predict(times, x))
    times = jnp.asarray(synthetic.times)
    scale = reference_scale(data)
    metrics: dict = {}
    for name in (TRAIN, VALID):
        part = synthetic.subset(name)
        metrics[name] = prediction_metrics(np.asarray(predict(times, jnp.asarray(part.x))), part, scale=scale)
    metrics["error_model"] = {}
    additive, proportional = data.noise(data.measured_names)
    for k, name in enumerate(data.measured_names):
        metrics["error_model"][name] = {
            "proportional": float(model.error.proportional[k]),
            "proportional_data": float(proportional[k]),
            "additive": float(model.error.additive[k]),
            "additive_data": float(additive[k]),
        }
    log_path = directory / "log.csv"
    log = []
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
    chosen = json.loads((directory / "run.json").read_text()).get("checkpoint", {}).get("step")
    metrics["gap"] = _gap(metrics, log, chosen)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if log:
        plot_learning(
            directory / "learning.png", log, f"{data.name}, {learning.name}: training", learning.training.loss
        )
    return metrics
