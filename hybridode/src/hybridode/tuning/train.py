"""A training run: generate the data, train, diagnose; files go below `hybridode.data.io.runs_dir`."""

import csv
import logging
import time
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.config import ConfigError, DataConfig
from hybridode.data.dataset import TEST, TRAIN, VALID, SyntheticData
from hybridode.data.io import dataset, reference_scale
from hybridode.setup.config import LearningConfig, check_trained, training_rng
from hybridode.setup.io.checkpoint import save_weights
from hybridode.setup.io.runs import new_run, update_record
from hybridode.setup.variants import REGISTRY, build
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.fit import FitSettings, TrialTimeout, fit
from hybridode.tuning.objective import objective

logger = logging.getLogger(__name__)


def train(
    data: DataConfig,
    learning: LearningConfig,
    variant: str,
    regenerate: bool = False,
) -> Path:
    """Trains a network on the data and evaluates it.

    Args:
        data: What is learned.
        learning: The network and its training.
        variant: Which model is trained, one of `config.TRAINED`.
        regenerate: Simulate the data again even if their file exists.

    Returns:
        The directory of the run with `data.toml`, `network.toml`, `run.json`,
        `weights.eqx`, `log.csv`, `metrics.json` (training and validation patients) and
        `learning.png`. The test patients are not used.
    """
    check_trained(variant)
    _weights(data, learning)
    synthetic = dataset(data, regenerate)
    directory = new_run(data, learning, variant)
    return train_run(directory, data, learning, synthetic, variant)


def train_run(
    directory: Path,
    data: DataConfig,
    learning: LearningConfig,
    synthetic: SyntheticData,
    variant: str,
    time_limit: float | None = None,
) -> Path:
    """Trains in the directory of a run which `new_run` made, and diagnoses it.

    This is what `train` does after the directory exists; a study makes the directories of its
    trials itself, to find them again when a training fails.

    Args:
        directory: The run.
        data: What is learned.
        learning: The network and its training.
        synthetic: The synthetic data.
        variant: Which model is trained, one of `config.TRAINED`.
        time_limit: Seconds after which the training stops at its next evaluation, `None` for no limit.

    Raises:
        FloatingPointError: The training loss is not finite.
        TrialTimeout: The time limit has passed at an evaluation.
    """
    started = time.monotonic()
    weights = _weights(data, learning)
    # the diagnosis and the evaluation read the run's own copy of the data file, in which a relative
    # path to the model no longer leads to it; the spread of the population is simulated here, once
    reference_scale(data)
    logger.info("run %s", directory)
    deadline = None if time_limit is None else time.monotonic() + time_limit

    def watch() -> None:
        if deadline is not None and time.monotonic() > deadline:
            raise TrialTimeout(f"the time limit of {time_limit:g} s has passed")

    parts = [synthetic.subset(TRAIN), synthetic.subset(VALID)]
    model = build(data, learning, synthetic, variant)
    rng = training_rng(data, learning)
    log: list[dict[str, float | int | str]] = []
    offset = 0
    # the horizon grows stage by stage; L-BFGS runs on the last, which is the whole curve.
    # Only the variants which solve an ODE use it, B and C train on the whole curve
    horizons = learning.training.horizons if REGISTRY[variant].uses_solver else (1.0,)
    for stage, horizon in enumerate(horizons):
        last = stage == len(horizons) - 1
        n_times = (
            len(synthetic.times)
            if last
            else min(max(round(horizon * len(synthetic.times)), 2), len(synthetic.times))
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
            warmup=learning.training.warmup,
        )
        times = jnp.asarray(synthetic.times[:n_times])
        model, stage_log = fit(
            model,
            _loss_on(times, learning.training.loss, weights),
            *((part.x, part.y[:, :n_times], part.mask[:, :n_times]) for part in parts),
            settings,
            rng,
            select=_loss_on(times, "mse", start=False) if learning.training.select == "mse" else None,
            watch=watch,
        )
        log += [{**entry, "step": int(entry["step"]) + offset} for entry in stage_log]
        offset += adam_steps
    save_weights(directory / "weights.eqx", model)
    with (directory / "log.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "phase", "train", "valid", "select", "grad_norm"])
        writer.writeheader()
        writer.writerows(log)
    # the checkpoint is a decision of the tuning: the lowest selection loss on the validation
    # patients of the last stage
    chosen = min(log[-len(stage_log) :], key=lambda entry: entry["select"])
    update_record(
        directory,
        subjects={part: int((synthetic.split == part).sum()) for part in (TRAIN, VALID, TEST)},
        training_seconds=round(time.monotonic() - started, 1),
        checkpoint={
            "chosen_on": VALID,
            "criterion": learning.training.select,
            "step": chosen["step"],
            "valid_loss": chosen["valid"],
            "select_loss": chosen["select"],
        },
    )
    diagnose(directory)
    return directory


def _loss_on(
    times: jax.Array, kind: str, weights: jax.Array | None = None, start: bool = True
) -> Callable[..., jax.Array]:
    """The loss of the measurements at the first `times` of the patients."""
    return lambda model, x, y, mask: objective(model, times, x, y, mask, kind, weights, start)


def _weights(data: DataConfig, learning: LearningConfig) -> jax.Array | None:
    """The weight of every observable in the loss, `None` where none is configured.

    Raises:
        ConfigError: A weight is given for a name which is no observable of the data.
    """
    named = learning.training.weights
    unknown = sorted(set(named) - set(data.observables))
    if unknown:
        raise ConfigError(f"[training.weights] names no observable of the data: {unknown}")
    if not named:
        return None
    # one weight per measured column, which in a projection are fewer than the observables of the file
    return jnp.asarray(np.array([named.get(name, 1.0) for name in data.measured_names]))
