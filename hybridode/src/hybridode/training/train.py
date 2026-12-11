"""A training run: generate the data, train, evaluate; files go below `hybridode.runs.runs_dir`."""

import csv
import logging
from pathlib import Path

import jax.numpy as jnp
from mlcore.checkpoint import save_weights
from mlcore.fit import FitSettings, fit

from hybridode.config import DataConfig, LearningConfig, check_output
from hybridode.data.io import dataset
from hybridode.evaluation.evaluate import evaluate
from hybridode.runs import new_run
from hybridode.training.loss import loss
from hybridode.training.seeds import training_rng
from hybridode.variants.simple_nn_surrogate import build

logger = logging.getLogger(__name__)


def train(
    data: DataConfig,
    learning: LearningConfig,
    regenerate: bool = False,
    output: str = "pointwise",
) -> Path:
    """Trains a network on the data and evaluates it.

    Args:
        data: What is learned.
        learning: The network and its training.
        regenerate: Simulate the panel again even if its file exists.
        output: The output form of the network, one of `config.OUTPUT_FORMS`.

    Returns:
        The directory of the run with `data.toml`, `network.toml`, `run.json`,
        `weights.eqx`, `log.csv`, `metrics.json` and the figures.
    """
    check_output(output)
    panel = dataset(data, regenerate)
    directory = new_run(data, learning, output)
    logger.info("run %s", directory)
    times = jnp.asarray(panel.times)
    parts = [panel.subset(train=True), panel.subset(train=False)]
    settings = FitSettings(
        batch_size=learning.training.batch_size,
        adam_steps=learning.training.adam_steps,
        learning_rate=learning.training.learning_rate,
        lbfgs_steps=learning.training.lbfgs_steps,
        eval_every=learning.training.eval_every,
        weight_decay=learning.training.weight_decay,
    )
    model, log = fit(
        build(data, learning, panel, output),
        lambda m, x, y, mask: loss(m, times, x, y, mask, learning.training.loss),
        *((part.x, part.y, part.mask) for part in parts),
        settings,
        training_rng(data, learning),
    )
    save_weights(directory / "weights.eqx", model)
    with (directory / "log.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "phase", "train", "valid"])
        writer.writeheader()
        writer.writerows(log)
    evaluate(directory)
    return directory
