"""The roles of a study: scientific cells enumerated, one nuisance sequence for every cell, guards."""

import pytest

from hybridode.data.config import ConfigError
from hybridode.tuning.space import (
    applicable,
    cells,
    n_trials,
    override_budget,
    parse_tuning_config,
    plan,
    sample,
)
from hybridode.tuning.study import envelope

HEAD = 'name = "s"\ngoal = "g"\n'
LR = '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e-4\nhigh = 1e-1\n'
WD = '[space."training.weight_decay"]\nrole = "nuisance"\nkind = "log"\nlow = 1e-6\nhigh = 1e-2\n'
WIDTH = '[space."network.width"]\nrole = "scientific"\nkind = "choice"\nvalues = [16, 32, 64]\n'
HORIZONS = '[space."training.horizons"]\nrole = "scientific"\nkind = "choice"\nvalues = [[1.0], [0.5, 1.0]]\n'
ARM_A = '[[arms]]\nname = "a"\n"training.loss" = "mse"\n'
DIFFERENT_KEYS = ARM_A + '[[arms]]\nname = "b"\n"training.noise" = "free"\n'
DEPTH = '[space."network.depth"]\nrole = "scientific"\nkind = "int"\nlow = 1\nhigh = 2\n'


def _study(budget: str, *tables: str) -> str:
    return HEAD + f"[budget]\n{budget}\n" + "".join(tables)


def test_every_scientific_cell_gets_the_same_nuisance_sequence() -> None:
    config = parse_tuning_config(_study("trials_per_cell = 5", LR, WD, WIDTH, DEPTH))
    grid = cells(config)
    assert len(grid) == 6 and n_trials(config) == 30
    # the cells are enumerated in a fixed order, the last quantity of the file fastest
    assert [values for _, values in grid][:3] == [
        {"network.width": 16, "network.depth": 1},
        {"network.width": 16, "network.depth": 2},
        {"network.width": 32, "network.depth": 1},
    ]
    trials = plan(config)
    assert len(trials) == 30
    by_cell: dict[int, list[dict]] = {k: [] for k in range(6)}
    for trial in trials:
        by_cell[trial.cell].append({k: v for k, v in trial.values.items() if k.startswith("training.")})
    reference = by_cell[0]
    assert len(reference) == 5 and len({tuple(v.values()) for v in reference}) == 5
    for k in range(1, 6):
        assert by_cell[k] == reference
    # a cell holds its own scientific values in every trial
    assert all(trial.values["network.width"] == grid[trial.cell][1]["network.width"] for trial in trials)


def test_the_trials_of_a_smaller_budget_are_a_prefix_and_cover_every_cell() -> None:
    config = parse_tuning_config(_study("trials_per_cell = 4", LR, WIDTH, DEPTH))
    trials = plan(config)
    assert [t.cell for t in trials[:6]] == [0, 1, 2, 3, 4, 5]
    shorter = override_budget(config, trials=9)
    assert shorter.trials == 9 and plan(shorter) == trials[:9]
    # one nuisance point per cell is already one full pass over the cells
    assert {t.cell for t in plan(override_budget(config, trials_per_cell=1))} == set(range(6))
    assert n_trials(override_budget(config, trials_per_cell=2)) == 12


def test_a_study_without_scientific_quantities_is_a_plain_sobol_sequence() -> None:
    config = parse_tuning_config(_study("trials = 6", LR, WD))
    assert len(cells(config)) == 1 and n_trials(config) == 6
    points = sample(config)
    assert len(points) == 6 and len({p["training.learning_rate"] for p in points}) == 6
    assert sample(parse_tuning_config(_study("trials = 3", LR, WD))) == points[:3]


def test_a_study_without_nuisance_quantities_has_one_trial_per_cell() -> None:
    config = parse_tuning_config(_study("trials_per_cell = 20", WIDTH, DEPTH))
    assert n_trials(config) == 6 and [t.values for t in plan(config)] == [v for _, v in cells(config)]


def test_arms_are_the_scientific_settings_which_combine_keys() -> None:
    arms = (
        '[[arms]]\nname = "mse"\n"training.loss" = "mse"\n"training.noise" = "free"\n'
        '[[arms]]\nname = "nll free"\n"training.loss" = "nll"\n"training.noise" = "free"\n'
        '[[arms]]\nname = "nll fixed"\n"training.loss" = "nll"\n"training.noise" = "fixed"\n'
    )
    config = parse_tuning_config(_study("trials_per_cell = 3", LR, WD, arms))
    grid = cells(config)
    assert [name for name, _ in grid] == ["mse", "nll free", "nll fixed"]
    assert grid[2][1] == {"training.loss": "nll", "training.noise": "fixed"}
    trials = plan(config)
    assert len(trials) == 9
    assert {(t.arm, t.values["training.loss"], t.values["training.noise"]) for t in trials} == {
        ("mse", "mse", "free"),
        ("nll free", "nll", "free"),
        ("nll fixed", "nll", "fixed"),
    }
    # the arms see the same learning rates and weight decays
    rates = {
        arm: [t.values["training.learning_rate"] for t in trials if t.arm == arm] for arm in grid_names(grid)
    }
    assert rates["mse"] == rates["nll free"] == rates["nll fixed"]
    # arms can be crossed with scientific quantities
    crossed = parse_tuning_config(_study("trials_per_cell = 1", LR, WIDTH, arms))
    assert len(cells(crossed)) == 9


def grid_names(grid: list) -> list[str]:
    return [name for name, _ in grid]


def test_a_quantity_of_one_variant_is_sampled_for_that_variant_only() -> None:
    conditional = (
        '[space."network.basis_functions"]\nrole = "scientific"\nkind = "choice"\nvalues = [6, 10]\n'
        'variants = ["c_spline"]\n'
        '[space."network.latent_size"]\nrole = "scientific"\nkind = "choice"\nvalues = [4, 8, 16]\n'
        'variants = ["e_latent_ode"]\n'
    )
    config = parse_tuning_config(_study("trials_per_cell = 2", LR, WIDTH, conditional))
    assert [p.key for p in applicable(config, "b_simple_nn")] == ["training.learning_rate", "network.width"]
    assert len(cells(config, "b_simple_nn")) == 3
    assert len(cells(config, "c_spline")) == 6 and len(cells(config, "e_latent_ode")) == 9
    assert n_trials(config, "e_latent_ode") == 18
    assert {t.values["network.latent_size"] for t in plan(config, "e_latent_ode")} == {4, 8, 16}
    assert "network.latent_size" not in plan(config, "c_spline")[0].values


@pytest.mark.parametrize(
    ("table", "variant", "message"),
    [
        (
            '[space."network.output_scale"]\nrole = "scientific"\nkind = "choice"\nvalues = [0.1, 1.0]\n',
            "g_ude",
            "output_scale",
        ),
        (
            '[space."network.output_scale"]\nrole = "scientific"\nkind = "choice"\nvalues = [0.1, 1.0]\n',
            "i_coupled",
            "output_scale",
        ),
        (
            HORIZONS,
            "b_simple_nn",
            "horizons",
        ),
        (
            HORIZONS,
            "c_spline",
            "horizons",
        ),
        ('[fixed]\n"network.output_scale" = 0.1\n', "h_pinn", "output_scale"),
        ('[fixed]\n"network.latent_size" = 4\n', "d_neural_ode", "latent_size"),
        ('[[arms]]\nname = "a"\n"network.basis_functions" = 6\n', "b_simple_nn", "basis_functions"),
    ],
)
def test_an_option_of_another_variant_is_refused(table: str, variant: str, message: str) -> None:
    config = parse_tuning_config(_study("trials = 2", LR, table))
    with pytest.raises(ConfigError, match=message):
        applicable(config, variant)
    with pytest.raises(ConfigError, match=message):
        plan(config, variant)


def test_the_options_of_a_variant_are_accepted_for_it() -> None:
    scale = '[space."network.output_scale"]\nrole = "scientific"\nkind = "choice"\nvalues = [0.1, 1.0]\n'
    horizons = HORIZONS
    config = parse_tuning_config(_study("trials_per_cell = 1", LR, scale, horizons))
    for variant in ("d_neural_ode", "e_latent_ode"):
        assert len(cells(config, variant)) == 4
    with pytest.raises(ConfigError, match="not variants"):
        parse_tuning_config(_study("trials = 1", LR + 'variants = ["x_ode"]\n'))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_study("trials = 3\ntrials_per_cell = 2", LR, WIDTH), "exactly one"),
        (_study("", LR, WIDTH), "exactly one"),
        (_study("trials_per_cell = 2", LR), "scientific"),
        (_study("trials_per_cell = 0", LR, WIDTH), "at least 1"),
        (
            _study("trials = 2", '[space."a.b"]\nrole = "scientific"\nkind = "log"\nlow = 1\nhigh = 2\n'),
            "enumerated",
        ),
        (
            _study(
                "trials_per_cell = 1",
                LR,
                ARM_A + '[[arms]]\nname = "a"\n"training.loss" = "nll"\n',
            ),
            "names must differ",
        ),
        (
            _study(
                "trials_per_cell = 1",
                LR,
                DIFFERENT_KEYS,
            ),
            "same keys",
        ),
        (_study("trials_per_cell = 1", LR, '[[arms]]\nname = "a"\n'), "at least one quantity"),
        (_study("trials_per_cell = 1", LR, '[[arms]]\nname = "a"\nloss = "mse"\n'), "table"),
        (
            _study("trials_per_cell = 1", LR, '[[arms]]\nname = "a"\n"training.learning_rate" = 1.0\n'),
            "in \\[space\\] and in \\[\\[arms\\]\\]",
        ),
        (
            _study(
                "trials_per_cell = 1",
                LR,
                '[[arms]]\nname = "a"\n"training.loss" = "mse"\n[fixed]\n"training.loss" = "nll"\n',
            ),
            "fixed",
        ),
    ],
)
def test_the_roles_are_checked(text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_tuning_config(text)


def test_override_budget_of_a_study_without_cells_refuses_trials_per_cell() -> None:
    config = parse_tuning_config(_study("trials = 6", LR))
    with pytest.raises(ConfigError, match="total budget"):
        override_budget(config, trials_per_cell=2)


def test_the_envelope_is_the_best_trial_of_each_cell() -> None:
    study = {
        "cells": [
            {"cell": 0, "arm": None, "values": {"network.width": 16}},
            {"cell": 1, "arm": None, "values": {"network.width": 32}},
        ],
        "trials": [
            {"cell": 0, "status": "ok", "select_loss": 0.5},
            {"cell": 0, "status": "ok", "select_loss": 0.2},
            {"cell": 1, "status": "failed", "select_loss": None},
            {"cell": 1, "status": "ok", "select_loss": 0.4},
            {"cell": 1, "status": "failed", "select_loss": None},
        ],
    }
    first, second = envelope(study)
    assert (first["best"], first["trials"], first["failed"]) == (0.2, 2, 0)
    assert (second["best"], second["trials"], second["failed"]) == (0.4, 3, 2)
    assert envelope({"trials": [{"status": "failed"}]})[0]["best"] is None
