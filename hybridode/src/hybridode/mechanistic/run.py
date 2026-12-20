"""The run of variant A, `a_mechanistic`: the published model is fitted, not trained.

A has no network, no weights and no checkpoint, so it has no run of `tuning/`. What it shares with the
other variants is the case (the data file, the split, the numerics) and the place of the run: the
directory `<runs>/<data>/<network>/a_mechanistic/<time>-<commit>` with `data.toml`, `network.toml`
(read for its name and recorded, nothing in it is used) and `run.json`, which has the same fields as the
run of a network. This module writes the directory and the record; the fit and the model validation are
`strategy.py`.
"""

import time
from pathlib import Path

import numpy as np

from hybridode.data.config import ConfigError, DataConfig
from hybridode.data.fitdata import from_panel
from hybridode.data.io import dataset
from hybridode.data.simulate import panel_model
from hybridode.mechanistic.predict import solver_settings
from hybridode.mechanistic.stages import stages_of_panel
from hybridode.mechanistic.strategy import choose, final_model, fit_stages, validate, write_validation
from hybridode.setup.config import LearningConfig
from hybridode.setup.runs import new_run, update_record

VARIANT = "a_mechanistic"


def fit_run(
    data: DataConfig,
    learning: LearningConfig,
    regenerate: bool = False,
    n_starts: int = 8,
    max_iterations: int = 200,
    directory: Path | None = None,
) -> Path:
    """Fits the model to the training patients of the simulated panel and validates the fit.

    The training patients enter the cost, the validation patients decide whether the fit is accepted
    (`strategy.validate`), and the test patients are not used: they are evaluated once, in the model
    evaluation. The strategy is `[fit] strategy` of the data file.

    Args:
        data: What is fitted; it needs `[fit.parameters]`.
        learning: The network file of the case, which A only records.
        regenerate: Simulate the panel again even if its file exists.
        n_starts: Starting points of the multistart of each stage.
        max_iterations: Iterations of one start at most.
        directory: The directory of the run, which must not exist; by default the one of `new_run`.

    Returns:
        The directory of the run: `data.toml`, `network.toml`, `run.json` with the estimates and the
        decision, `validation.json` and an `optimization_result.tsv` per stage.

    Raises:
        ConfigError: The data file has no `[fit.parameters]`, or no stage has a training curve.
    """
    if not data.fit_parameters:
        raise ConfigError(f"the data file {data.name} has no [fit.parameters]: nothing to fit")
    panel = dataset(data, regenerate)
    fit_data = from_panel(panel, data, kinds={"train": "training", "valid": "validation"})
    fits_of = {name: observable.fit for name, observable in data.observables.items()}
    stages, skipped = stages_of_panel(fit_data, data.fit_parameters, fits_of, data.fit_strategy)
    if not stages:
        raise ConfigError(f"no training curve for any stage of {data.name}: left out {skipped}")
    directory = new_run(data, learning, VARIANT, directory)
    settings = solver_settings(data.numerics)
    started = time.perf_counter()
    # the multistart draws its starting points from the seed 0, whatever the training seed of the case is
    fits = fit_stages(panel_model(data), stages, settings, n_starts, max_iterations)
    seconds = time.perf_counter() - started
    for stage_fit in fits:
        folder = directory / stage_fit.stage.name
        folder.mkdir()
        stage_fit.result.write(folder / "optimization_result.tsv")
    every_point = stages_of_panel(fit_data, data.fit_parameters, fits_of, "global")[0][0].data
    decision = validate(final_model(fits), every_point, settings, data.fit_strategy)
    holds = choose([decision])
    write_validation(directory / "validation.json", [decision], holds)
    estimates = {
        name: float(value)
        for stage_fit in fits
        for name, value in zip(stage_fit.objective.names, stage_fit.best, strict=True)
    }
    update_record(
        directory,
        fit={
            "strategy": data.fit_strategy,
            "starts": n_starts,
            "iterations": max_iterations,
            "seconds": round(seconds, 1),
            "estimates": estimates,
            "accepted": holds.accepted,
            "rmse_training": holds.training,
            "rmse_validation": holds.validation if np.isfinite(holds.validation) else None,
        },
    )
    return directory
