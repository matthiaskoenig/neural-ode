"""A training run: generate the data, train, evaluate; files go below `hybridode.runs.runs_dir`."""

import csv
import logging
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp

from hybridode.config import ConfigError, DataConfig, LearningConfig, check_output, check_variant
from hybridode.data.io import dataset
from hybridode.evaluation.evaluate import evaluate
from hybridode.mlcore.checkpoint import save_weights
from hybridode.mlcore.fit import FitSettings, fit
from hybridode.runs import new_run
from hybridode.training.loss import loss
from hybridode.training.seeds import training_rng
from hybridode.variants import build

logger = logging.getLogger(__name__)


def train(
    data: DataConfig,
    learning: LearningConfig,
    regenerate: bool = False,
    variant: str = "simple_nn",
    output: str = "pointwise",
) -> Path:
    """Trains a network on the data and evaluates it.

    Args:
        data: What is learned.
        learning: The network and its training.
        regenerate: Simulate the panel again even if its file exists.
        variant: How the network is used, one of `config.VARIANTS`.
        output: The output form of the SimpleNN-Surrogate, one of `config.OUTPUT_FORMS`;
            the variants which solve an ODE have none.

    Returns:
        The directory of the run with `data.toml`, `network.toml`, `run.json`,
        `weights.eqx`, `log.csv`, `metrics.json` and the figures.
    """
    check_output(output)
    if check_variant(variant) != "simple_nn" and output != "pointwise":
        raise ConfigError(f"the output form is for the variant simple_nn, not {variant}")
    panel = dataset(data, regenerate)
    directory = new_run(data, learning, variant, output)
    logger.info("run %s", directory)
    parts = [panel.subset(train=True), panel.subset(train=False)]
    model = build(data, learning, panel, variant, output)
    rng = training_rng(data, learning)
    log: list[dict[str, float | int | str]] = []
    offset = 0
    # the horizon grows stage by stage; L-BFGS runs on the last, which is the whole curve.
    # Only the variants which solve an ODE use it, the SimpleNN-Surrogate trains on the whole curve
    horizons = (1.0,) if variant == "simple_nn" else learning.training.horizons
    for stage, horizon in enumerate(horizons):
        last = stage == len(horizons) - 1
        n_times = (
            len(panel.times) if last else min(max(round(horizon * len(panel.times)), 2), len(panel.times))
        )
        adam_steps = learning.training.adam_steps // len(horizons) + (
            learning.training.adam_steps % len(horizons) if last else 0
        )
        settings = FitSettings(
            batch_size=learning.training.batch_size,
            adam_steps=adam_steps,
            learning_rate=learning.training.learning_rate,
            lbfgs_steps=learning.training.lbfgs_steps if last else 0,
            eval_every=learning.training.eval_every,
            weight_decay=learning.training.weight_decay,
        )
        model, stage_log = fit(
            model,
            _loss_on(jnp.asarray(panel.times[:n_times]), learning.training.loss),
            *((part.x, part.y[:, :n_times], part.mask[:, :n_times]) for part in parts),
            settings,
            rng,
        )
        log += [{**entry, "step": int(entry["step"]) + offset} for entry in stage_log]
        offset += adam_steps
    save_weights(directory / "weights.eqx", model)
    with (directory / "log.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "phase", "train", "valid"])
        writer.writeheader()
        writer.writerows(log)
    evaluate(directory)
    return directory


def _loss_on(times: jax.Array, kind: str) -> Callable[..., jax.Array]:
    """The loss of the measurements at the first `times` of the patients."""
    return lambda model, x, y, mask: loss(model, times, x, y, mask, kind)
