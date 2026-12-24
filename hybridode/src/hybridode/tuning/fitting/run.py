"""The run of variant A: the published model is fitted, not trained.

A has no network and no checkpoint, so it has no run of `tuning/`. What it shares with the other variants
is the case (the data file, the split, the numerics) and the place of the run: the directory
`<runs>/<data>/<variant>/<time>-<commit>` with `data.toml`, `run.json` (`network` is `null`: there is
none) and `weights.eqx`, whose weights are the fitted parameters. This module writes the directory and
the record; the fit and the model validation are `strategy.py`.
"""

import time
from pathlib import Path

import numpy as np

from hybridode.data.config import ConfigError, DataConfig
from hybridode.data.dataset import TEST, TRAIN, VALID
from hybridode.data.fitdata import from_synthetic
from hybridode.data.io import dataset, reference_scale
from hybridode.data.simulate import mechanistic_model
from hybridode.setup.io.checkpoint import save_weights
from hybridode.setup.io.runs import COVARIANCE_FILE, new_run, update_record
from hybridode.setup.variants.a_mechanistic import VARIANT, MechanisticModel, solver_settings
from hybridode.tuning.fitting.recovery import recovery_material, reference_values, write_covariance
from hybridode.tuning.fitting.stages import stages_of_synthetic
from hybridode.tuning.fitting.strategy import choose, final_model, fit_stages, validate, write_validation


def fit_run(
    data: DataConfig,
    regenerate: bool = False,
    n_starts: int = 8,
    max_iterations: int = 200,
    directory: Path | None = None,
) -> Path:
    """Fits the model to the training patients of the synthetic data and validates the fit.

    The training patients enter the cost, the validation patients decide whether the fit is accepted
    (`strategy.validate`), and the test patients are not used: they are evaluated once, in the model
    evaluation. The strategy is `[fit] strategy` of the data file.

    Args:
        data: What is fitted: `DataConfig.fit_parameters`. Without any (every parameter varies as a known
            input of the trajectories, `vary_parameters = true`) nothing is fitted, and the run is the
            `reference_run` of the model with its known inputs (no multistart).
        regenerate: Simulate the data again even if their file exists.
        n_starts: Starting points of the multistart of each stage.
        max_iterations: Iterations of one start at most.
        directory: The directory of the run, which must not exist; by default the one of `new_run`.

    Returns:
        The directory of the run: `data.toml`, `run.json` with the estimates, the decision and the material
        of the recovery of the generating values (`recovery`, counted by `evaluation.recovery`),
        `validation.json`, the covariance of the parameters of every stage (`fisher_covariance.json`) and an
        `optimization_result.tsv` per stage.

    Raises:
        ConfigError: No stage has a training curve.
    """
    if not data.fit_parameters:
        return reference_run(data, regenerate, directory)
    synthetic = dataset(data, regenerate)
    fit_data = from_synthetic(synthetic, data, kinds={"train": "training", "valid": "validation"})
    fits_of = {name: observable.fit for name, observable in data.observables.items()}
    stages, skipped = stages_of_synthetic(fit_data, data.fit_parameters, fits_of, data.fit_strategy)
    if not stages:
        raise ConfigError(f"no training curve for any stage of {data.name}: left out {skipped}")
    directory = new_run(data, None, VARIANT, directory)
    # the evaluation reads the run's own copy of the data file, in which a relative path to the model
    # no longer leads to it; the spread of the population is simulated here, once
    reference_scale(data)
    settings = solver_settings(data.numerics)
    started = time.perf_counter()
    # the multistart draws its starting points from the seed 0, whatever the training seed of the case is
    fits = fit_stages(mechanistic_model(data), stages, settings, n_starts, max_iterations)
    seconds = time.perf_counter() - started
    for stage_fit in fits:
        folder = directory / stage_fit.stage.name
        folder.mkdir()
        stage_fit.result.write(folder / "optimization_result.tsv")
    every_point = stages_of_synthetic(fit_data, data.fit_parameters, fits_of, "global")[0][0].data
    decision = validate(final_model(fits), every_point, settings, data.fit_strategy)
    holds = choose([decision])
    write_validation(directory / "validation.json", [decision], holds)
    estimates = {
        name: float(value)
        for stage_fit in fits
        for name, value in zip(stage_fit.objective.names, stage_fit.best, strict=True)
    }
    model = mechanistic_model(data)
    found = recovery_material(fits, reference_values(data, model))
    # the weights of A are the fitted parameters; a parameter of a stage without a training curve keeps
    # its value in the model
    fitted = reference_values(data, model) | estimates
    save_weights(
        directory / "weights.eqx",
        MechanisticModel.create(data, synthetic, {n: fitted[n] for n in data.fit_parameters}, model),
    )
    write_covariance(directory / COVARIANCE_FILE, fits)
    update_record(
        directory,
        subjects={part: int((synthetic.split == part).sum()) for part in (TRAIN, VALID, TEST)},
        fit={
            "strategy": data.fit_strategy,
            "starts": n_starts,
            "iterations": max_iterations,
            "seconds": round(seconds, 1),
            "estimates": estimates,
            "recovery": found,
            "accepted": holds.accepted,
            "rmse_training": holds.training,
            "rmse_validation": holds.validation if np.isfinite(holds.validation) else None,
        },
    )
    return directory


def reference_run(data: DataConfig, regenerate: bool = False, directory: Path | None = None) -> Path:
    """The run of the model as it is, not fitted: the known inputs of the case, validated as they are.

    This is the reference which the models that learn are compared with: the model which generated the data,
    with its values in the SBML file for every parameter which is not a column of the patients, whatever
    `vary_parameters` says and whether the case has parameters to fit. There is no multistart and no
    covariance and `fit.estimates` is empty; the weights are the values of the model. The model validation
    compares the error on the training and on the validation curves, as for a fit.

    Args:
        data: The case.
        regenerate: Simulate the data again even if their file exists.
        directory: The directory of the run, which must not exist; by default the one of `new_run`.

    Returns:
        The directory of the run: `data.toml`, `run.json`, `validation.json` and `weights.eqx`.
    """
    synthetic = dataset(data, regenerate)
    fit_data = from_synthetic(synthetic, data, kinds={"train": "training", "valid": "validation"})
    directory = new_run(data, None, VARIANT, directory)
    reference_scale(data)
    model = mechanistic_model(data)
    decision = validate(model, fit_data, solver_settings(data.numerics), data.fit_strategy)
    holds = choose([decision])
    write_validation(directory / "validation.json", [decision], holds)
    # the weights are the parameters which a fit would adjust, at their values in the model (none, if every
    # parameter is a column of the patients): the run is then read back as the model which `build` makes
    start = reference_values(data, model)
    save_weights(directory / "weights.eqx", MechanisticModel.create(data, synthetic, start, model))
    update_record(
        directory,
        subjects={part: int((synthetic.split == part).sum()) for part in (TRAIN, VALID, TEST)},
        fit={
            "strategy": data.fit_strategy,
            "starts": 0,
            "iterations": 0,
            "seconds": 0.0,
            "estimates": {},
            "recovery": None,
            "accepted": holds.accepted,
            "rmse_training": holds.training,
            "rmse_validation": holds.validation if np.isfinite(holds.validation) else None,
        },
    )
    return directory
