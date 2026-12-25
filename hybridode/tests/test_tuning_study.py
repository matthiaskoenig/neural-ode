"""The tuning layer: search space, sampler, studies with their failures, repetition, figures and record."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from hybridode.data.config import ConfigError, DataConfig, override_data_config, read_data_config, with_regime
from hybridode.setup.config import TRAINED, LearningConfig, override_learning_config, read_learning_config
from hybridode.setup.io.load import load
from hybridode.tuning.numerics import check_numerics
from hybridode.tuning.record import write_record
from hybridode.tuning.repeat import repeat
from hybridode.tuning.space import (
    Parameter,
    TuningConfig,
    applicable,
    cells,
    n_trials,
    override_budget,
    parse_tuning_config,
    plan,
    read_tuning_config,
    read_tuning_rounds,
    round_applies,
    sample,
)
from hybridode.tuning.study import (
    best_trial,
    classify,
    failures,
    numerics_choice,
    read_study,
    run_study,
)
from hybridode.tuning.study_plots import plot_study

from .conftest import CONFIGS

TUNING = CONFIGS / "tuning.toml"
ROUNDS = ("01_numerics", "02_trainability", "03_objective", "04_capacity")


def _config(trials: int = 12, **fixed: object) -> TuningConfig:
    space = (
        Parameter("training.learning_rate", "nuisance", "log", low=1e-4, high=1e-1),
        Parameter("training.warmup", "nuisance", "float", low=0.0, high=0.2),
        Parameter("network.width", "scientific", "int", low=8, high=10),
        Parameter("training.horizons", "scientific", "choice", values=([1.0], [0.5, 1.0])),
    )
    return TuningConfig("test", "a goal", trials, None, 3, space, fixed)


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_the_rounds_of_the_repository_are_one_file() -> None:
    rounds = read_tuning_rounds(TUNING)
    assert tuple(config.name for config in rounds) == ROUNDS
    # the budget, the fixed quantity and the learning rate are written once and shared by every round
    assert {config.time_limit for config in rounds} == {1800.0} and {
        config.sampler_seed for config in rounds
    } == {0}
    assert all("training.learning_rate" in {p.key for p in config.space} for config in rounds)
    # a round by its name is the round of the list, and the text of it reads back as the same study
    for config in rounds:
        assert read_tuning_config(TUNING, config.name) == config
        assert parse_tuning_config(config.text) == config
    with pytest.raises(ConfigError, match="name one"):
        read_tuning_config(TUNING)
    with pytest.raises(ConfigError, match="no round"):
        read_tuning_config(TUNING, "05_refinement")


def test_a_file_of_one_study_has_no_rounds(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "one.toml",
        'name = "s"\ngoal = "g"\n[budget]\ntrials = 2\n[space."a.b"]\nrole = "nuisance"\nkind = "log"\n'
        "low = 1\nhigh = 2\n",
    )
    assert read_tuning_config(path).name == "s"
    with pytest.raises(ConfigError, match="no \\[rounds\\]"):
        read_tuning_config(path, "s")
    with pytest.raises(ConfigError, match="no \\[rounds\\]"):
        read_tuning_rounds(path)


def test_a_round_may_replace_the_shared_budget_and_has_only_known_tables(tmp_path: Path) -> None:
    head = '[budget]\ntime_limit = 60\n[space."a.b"]\nrole = "nuisance"\nkind = "log"\nlow = 1\nhigh = 2\n'
    path = _write(
        tmp_path / "rounds.toml",
        head + '[rounds.r1]\ngoal = "g"\n[rounds.r1.budget]\ntrials = 3\ntime_limit = 5\n',
    )
    config = read_tuning_config(path, "r1")
    assert (config.trials, config.time_limit) == (3, 5.0) and [p.key for p in config.space] == ["a.b"]
    path.write_text(head + '[rounds.r1]\ngoal = "g"\ntrials = 3\n')
    with pytest.raises(ConfigError, match="its tables are"):
        read_tuning_config(path, "r1")
    path.write_text("[decision]\nself_consistency = 1.0\n" + head + '[rounds.r1]\ngoal = "g"\n')
    with pytest.raises(ConfigError, match="no tables of the top level"):
        read_tuning_config(path, "r1")


@pytest.mark.parametrize("name", ROUNDS)
def test_tuning_of_the_repository(name: str) -> None:
    config = read_tuning_config(TUNING, name)
    assert config.name == name and (config.space or config.arms) and config.goal
    assert config.fixed["training.select"] == "mse"  # every round is judged by the same quantity
    # every round can be planned for the variants it is about, and every cell has the same nuisance points
    for variant in TRAINED:
        if name.startswith("01_") and variant not in ("d_neural_ode", "e_latent_ode"):
            with pytest.raises(ConfigError, match="does not apply"):
                plan(config, variant)
            continue
        planned = plan(config, variant)
        grid = cells(config, variant)
        assert len(planned) == len(grid) * config.trials_per_cell
        nuisance = [p.key for p in applicable(config, variant) if p.role == "nuisance"]
        points = [
            [tuple(t.values[key] for key in nuisance) for t in planned if t.cell == k]
            for k in range(len(grid))
        ]
        assert all(mine == points[0] for mine in points)


def test_the_numerics_round_chooses_by_consistency_and_cost() -> None:
    config = read_tuning_config(TUNING, "01_numerics")
    assert config.consistency == 0.01 and len(config.arms) == 4
    # the quantities of the solver belong to the variants which solve an ODE
    assert {parameter.key for parameter in config.space} == {"training.learning_rate"}


def test_the_solver_setting_is_chosen_by_consistency_then_cost_not_by_the_loss() -> None:
    def trial(cell: int, consistency: float, steps: float, loss: float) -> dict:
        return {
            "cell": cell,
            "status": "ok",
            "select_loss": loss,
            "self_consistency": consistency,
            "solver_steps": {"mean": steps},
        }

    study = {
        "cells": [{"cell": k, "arm": f"c{k}", "values": {}} for k in range(4)],
        "trials": [
            trial(0, 0.5, 10, 0.001),  # the lowest loss, but loose
            trial(0, 0.7, 10, 0.002),
            trial(1, 0.005, 60, 0.02),  # consistent and cheap enough
            trial(1, 0.008, 62, 0.03),
            trial(2, 0.0001, 200, 0.02),  # consistent but costly
            {"cell": 3, "status": "failed", "failure": "step_limit", "select_loss": None},
        ],
    }
    result = numerics_choice(study, 0.01)
    assert [entry["consistent"] for entry in result] == [False, True, True, False]
    assert [entry["chosen"] for entry in result] == [False, True, False, False]
    assert result[3]["steps"] is None and result[1]["steps"] == 61.0
    assert not any(entry["chosen"] for entry in numerics_choice(study, 1e-6))


def test_the_capacity_round_has_conditional_quantities() -> None:
    config = read_tuning_config(TUNING, "04_capacity")
    assert len(cells(config, "b_simple_nn")) == 6  # width 32, 64, 128 times depth 2, 3
    assert len(cells(config, "c_spline")) == 18  # and 8, 12, 16 basis functions
    assert len(cells(config, "e_latent_ode")) == 18  # and the latent size 4, 8, 16
    assert len(cells(config, "d_neural_ode")) == 6
    assert n_trials(config, "b_simple_nn") == 120  # 20 trials per cell


def test_the_trainability_round_uses_horizons_for_the_ode_variants_only() -> None:
    config = read_tuning_config(TUNING, "02_trainability")
    # the output scale is the one scientific quantity: three cells, 60 trials, whatever the variant
    assert all(
        len(cells(config, v)) == 3 for v in ("b_simple_nn", "c_spline", "d_neural_ode", "e_latent_ode")
    )
    assert n_trials(config, "b_simple_nn") == n_trials(config, "e_latent_ode") == 60
    # the learning rate and the warmup are tuned for every variant, the horizons for the ODE variants only
    for variant, horizons in (("b_simple_nn", False), ("d_neural_ode", True)):
        points = sample(config, variant)
        assert all(("training.horizons" in point) is horizons for point in points)
        assert {"training.learning_rate", "training.warmup"} <= set(points[0])


def test_the_objective_round_compares_three_arms() -> None:
    config = read_tuning_config(TUNING, "03_objective")
    assert [arm.name for arm in config.arms] == ["mse", "nll, free noise", "nll, fixed noise"]
    assert {arm.values["training.noise"] for arm in config.arms} == {"free", "fixed"}
    assert len(cells(config, "b_simple_nn")) == 3 and n_trials(config, "b_simple_nn") == 60


def test_sampler() -> None:
    config = _config(120)  # six cells, twenty points of the nuisance sequence in each
    points = sample(config)
    assert points == sample(config) and len(points) == 120
    # the first trials do not depend on the budget: a study can be extended
    assert sample(replace(config, trials=5)) == points[:5]
    assert sample(replace(config, trials=1)) == points[:1]
    assert sample(replace(config, sampler_seed=4)) != points
    for point in points:
        assert 1e-4 <= point["training.learning_rate"] <= 1e-1
        assert 0.0 <= point["training.warmup"] <= 0.2
        assert isinstance(point["network.width"], int) and 8 <= point["network.width"] <= 10
        assert point["training.horizons"] in ([1.0], [0.5, 1.0])
    # the scientific values are enumerated, the nuisance values cover the decades
    assert {(p["network.width"], tuple(p["training.horizons"])) for p in points} == {
        (width, horizons) for width in (8, 9, 10) for horizons in ((1.0,), (0.5, 1.0))
    }
    rates = sorted(point["training.learning_rate"] for point in points)
    assert rates[0] < 3e-4 and rates[-1] > 3e-2


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('[budget]\ntrials = 0\n[space."a.b"]\nrole = "nuisance"\nkind = "log"\nlow = 1\nhigh = 2', "trials"),
        ('[budget]\ntrials = 2\n[space.lr]\nrole = "nuisance"\nkind = "log"\nlow = 1\nhigh = 2', "table"),
        ('[budget]\ntrials = 2\n[space."a.b"]\nrole = "other"\nkind = "log"\nlow = 1\nhigh = 2', "role"),
        ('[budget]\ntrials = 2\n[space."a.b"]\nrole = "nuisance"\nkind = "sine"\nlow = 1\nhigh = 2', "kind"),
        (
            '[budget]\ntrials = 2\n[space."a.b"]\nrole = "nuisance"\nkind = "log"\nlow = 0\nhigh = 2',
            "low > 0",
        ),
        (
            '[budget]\ntrials = 2\n[space."a.b"]\nrole = "nuisance"\nkind = "log"\nlow = 3\nhigh = 2',
            "low < high",
        ),
        ('[budget]\ntrials = 2\n[space."a.b"]\nrole = "nuisance"\nkind = "choice"', "values"),
        (
            '[budget]\ntrials = 2\n[space."a.b"]\nrole = "nuisance"\nkind = "int"\nlow = 1.5\nhigh = 3',
            "whole",
        ),
        (
            '[budget]\ntrials = 2\n[space."a.b"]\nrole = "nuisance"\nkind = "log"\nlow = 1\nhigh = 2\n'
            '[fixed]\n"a.b" = 1',
            "fixed",
        ),
        ("[budget]\ntrials = 2\n[space]", "at least one"),
    ],
)
def test_tuning_errors(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        read_tuning_config(_write(tmp_path / "study.toml", 'name = "s"\ngoal = "g"\n' + text))


def test_override(small_learning: LearningConfig, tmp_path: Path) -> None:
    """The trials change keys of the network file; the text is what was run and reads back the same."""
    values = {"training.learning_rate": 1e-5, "network.width": 16, "training.horizons": [0.5, 1.0]}
    changed = override_learning_config(small_learning, {**values, "training.weights.C": 2.0})
    assert changed.network.width == 16 and changed.training.learning_rate == 1e-5
    assert changed.training.horizons == (0.5, 1.0) and changed.training.weights == {"C": 2.0}
    assert changed.name == small_learning.name and changed.network.depth == small_learning.network.depth
    path = _write(tmp_path / "changed.toml", changed.text)
    assert read_learning_config(path) == changed
    with pytest.raises(ConfigError, match="activation"):
        override_learning_config(small_learning, {"network.activation": "sine"})
    with pytest.raises(ConfigError, match="table"):
        override_learning_config(small_learning, {"width": 3})


def test_override_budget_changes_the_budget_only(tmp_path: Path) -> None:
    """A walk-through overrides trials and time_limit of a round; its space, roles and comments stay."""
    base = read_tuning_config(TUNING, "04_capacity")
    quick = override_budget(base, trials=3, time_limit=60)
    assert (quick.trials, quick.time_limit) == (3, 60.0)
    assert quick.space == base.space and quick.fixed == base.fixed and quick.sampler_seed == base.sampler_seed
    assert "time_limit = 60" in quick.text and "trials = 3" in quick.text
    # the trials of a smaller budget are the first of the larger one
    assert sample(quick, "b_simple_nn") == sample(base, "b_simple_nn")[:3]
    assert override_budget(base, trials_per_cell=1).trials_per_cell == 1
    # a file without a time limit gets one
    bare = _write(tmp_path / "bare.toml", base.text.replace("time_limit = 1800", ""))
    assert read_tuning_config(bare).time_limit is None
    assert override_budget(read_tuning_config(bare), time_limit=5).time_limit == 5.0


def test_classify() -> None:
    assert classify(FloatingPointError("x")) == "nan"
    assert classify(RuntimeError("The maximum number of solver steps was reached.")) == "step_limit"
    assert classify(ValueError("a bug")) is None


@pytest.fixture(scope="module")
def tiny(small_learning: LearningConfig) -> LearningConfig:
    """A training which takes seconds: the base of the studies of the tests."""
    values = {"training.adam_steps": 40, "training.lbfgs_steps": 3, "training.eval_every": 20}
    return override_learning_config(small_learning, {**values, "training.batch_size": 16})


def _study(tmp_path: Path, **budget: object) -> TuningConfig:
    space = (
        '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e-3\nhigh = 3e-2\n'
        '[space."network.width"]\nrole = "scientific"\nkind = "choice"\nvalues = [8, 16]\n'
        '[fixed]\n"training.select" = "objective"\n'
    )
    budget_text = "\n".join(f"{key} = {value}" for key, value in {"trials": 3, **budget}.items())
    return read_tuning_config(
        _write(tmp_path / "study.toml", f'name = "tiny"\ngoal = "a test"\n[budget]\n{budget_text}\n{space}')
    )


def test_study(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    """A study of the SimpleNN-Proxy: trials, files, figures, repetition and record."""
    tuning = _study(tmp_path, time_limit=600)
    directory = run_study(small_config, tiny, tuning, "b_simple_nn")
    assert directory.parent.name == "b_simple_nn" and directory.parent.parent.name == "studies"
    assert {"data.toml", "network.toml", "tuning.toml", "study.json"} <= {
        path.name for path in directory.iterdir()
    }
    study = read_study(directory)
    assert len(study["trials"]) == 3 and all(trial["status"] == "ok" for trial in study["trials"])
    points = sample(tuning)
    for i, trial in enumerate(study["trials"]):
        assert (
            trial["values"] == points[i] and trial["solver_steps"] is None
            if "solver_steps" in trial
            else True
        )
        run = json.loads((directory / f"trial-{i:03d}" / "run.json").read_text())
        assert run["study"] == "tiny" and run["trial"] == i and run["values"] == points[i]
        assert run["checkpoint"]["criterion"] == "objective"
        # the configuration which was run is in the trial
        learning = read_learning_config(directory / f"trial-{i:03d}" / "network.toml")
        assert learning.training.learning_rate == points[i]["training.learning_rate"]
        assert (
            learning.network.width == points[i]["network.width"] and learning.training.select == "objective"
        )
    assert failures(study) == {"nan": 0, "step_limit": 0, "timeout": 0}
    best = best_trial(study)
    assert best["select_loss"] == min(trial["select_loss"] for trial in study["trials"])

    figures = plot_study(directory)
    assert {path.name for path in figures} == {
        "axis-training.learning_rate.png",
        "axis-network.width.png",
        "learning-curves.png",
        "grad-norm.png",
        "noise-parameters.png",
    }
    assert all(path.is_file() for path in figures)
    # a point for every finished trial in the figure of a quantity, a panel for every trial in the curves
    done = [trial for trial in study["trials"] if trial["status"] == "ok"]
    assert len(drawn["axis-network.width.png"].axes[0].collections[0].get_offsets()) == len(done)
    panels = [axis for axis in drawn["learning-curves.png"].axes if axis.get_visible()]
    assert len(panels) == len(study["trials"])
    # the isolation curve is the lower envelope of the scientific quantity, none of a nuisance quantity
    width = drawn["axis-network.width.png"].axes[0]
    paired = drawn["axis-network.width.png"].axes[1].lines
    assert [line.get_label() for line in paired] == ["train", "validation"]
    assert len(drawn["axis-training.learning_rate.png"].axes) == 1
    envelope_line = next(line for line in width.lines if line.get_label().startswith("lower envelope"))
    lowest = {}
    for trial in done:
        lowest[trial["values"]["network.width"]] = min(
            lowest.get(trial["values"]["network.width"], 1e9), trial["select_loss"]
        )
    assert sorted(envelope_line.get_ydata()) == pytest.approx(sorted(lowest.values()))
    assert not any(
        line.get_label().startswith("lower")
        for line in drawn["axis-training.learning_rate.png"].axes[0].lines
    )
    assert not width.patches  # no equivalence band before the best trial is repeated
    # one gradient norm line per trial, from the log of the training
    assert len(drawn["grad-norm.png"].axes[0].lines) == len(done)
    # no trial trains an error model (the loss is the mean squared error): the figure says so
    assert "no finished trial trains" in drawn["noise-parameters.png"].axes[0].texts[0].get_text()

    result = repeat(directory, n_seeds=2)
    assert result["trial"] == best["trial"] and result["seeds"] == [0, 1]
    assert result["select_loss"]["n"] == 2 and result["select_loss"]["std"] >= 0
    assert (directory / f"repeat-{best['trial']:03d}" / "seed-1" / "weights.eqx").is_file()
    assert json.loads((directory / f"repeat-{best['trial']:03d}.json").read_text()) == result
    seeds = [
        read_learning_config(directory / f"repeat-{best['trial']:03d}" / f"seed-{seed}" / "network.toml")
        for seed in (0, 1)
    ]
    assert [config.training.seed for config in seeds] == [0, 1]

    # with the repeated best trial the equivalence band is drawn around its mean
    plot_study(directory)
    band = drawn["axis-network.width.png"].axes[0].patches
    assert len(band) == 1
    spread = result["select_loss"]
    assert band[0].get_y() == pytest.approx(spread["mean"] - spread["std"])
    assert band[0].get_height() == pytest.approx(2 * spread["std"])

    text = write_record(directory, "adopt").read_text()
    assert "Verdict: **adopt**" in text and "2 seeds of trial" in text
    assert "`training.learning_rate` (nuisance, 0.001 to 0.03): 0.003 ->" in text
    assert "Failed trials: 0 of 3" in text and "`training.select` = objective (was mse)" in text
    assert len(text.splitlines()) <= 20
    with pytest.raises(ValueError, match="verdict"):
        write_record(directory, "maybe")


@pytest.mark.parametrize("regime", ["noise_free", "noisy"])
def test_a_study_of_arms_has_a_figure_per_arm_and_a_record_of_its_cells(
    regime: str, small_config: DataConfig, tiny: LearningConfig, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    small_config = with_regime(small_config, regime)
    text = (
        'name = "arms"\ngoal = "g"\n[budget]\ntrials_per_cell = 2\n'
        '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e-3\nhigh = 3e-2\n'
        '[[arms]]\nname = "mse"\n"training.loss" = "mse"\n"training.noise" = "free"\n'
        '[[arms]]\nname = "nll, free"\n"training.loss" = "nll"\n"training.noise" = "free"\n'
        '[fixed]\n"training.select" = "mse"\n'
    )
    directory = run_study(
        small_config, tiny, read_tuning_config(_write(tmp_path / "arms.toml", text)), "b_simple_nn"
    )
    study = read_study(directory)
    assert [trial["arm"] for trial in study["trials"]] == ["mse", "nll, free"] * 2
    # the arms see the same learning rates
    rates = [trial["values"]["training.learning_rate"] for trial in study["trials"]]
    assert rates[0] == rates[1] and rates[2] == rates[3]
    assert {path.name for path in plot_study(directory)} >= {
        "axis-arms.png",
        "axis-training.learning_rate.png",
    }
    axis = drawn["axis-arms.png"].axes[0]
    assert [label.get_text() for label in axis.get_xticklabels()] == ["mse", "nll, free"]
    free = [t for t in study["trials"] if t["arm"] == "nll, free"]
    assert "nll, free" in write_record(directory).read_text()
    # the error model is drawn for the trials of the arm which trains it, against the noise of the data
    noise = drawn["noise-parameters.png"].axes
    assert len(noise) == 2 * len(small_config.measured_names)
    expected = zip(*small_config.noise(small_config.measured_names), strict=True)
    for axis, value in zip(noise, (v for pair in expected for v in pair), strict=True):
        if value:
            assert axis.lines[0].get_ydata()[0] == pytest.approx(value)
        else:
            assert not axis.lines and any(t.get_text() == "noise of the data: 0" for t in axis.texts)
    assert all(len(axis.collections[0].get_offsets()) == len(free) for axis in noise)


def test_failed_trials_are_classified_and_counted(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path
) -> None:
    """A time limit of zero fails every trial at its first evaluation; the study goes on and counts them."""
    directory = run_study(small_config, tiny, _study(tmp_path, time_limit=0), "b_simple_nn")
    study = read_study(directory)
    assert [trial["failure"] for trial in study["trials"]] == ["timeout"] * 3
    assert failures(study) == {"nan": 0, "step_limit": 0, "timeout": 3}
    assert best_trial(study) is None
    run = json.loads((directory / "trial-000" / "run.json").read_text())
    assert run["failure"] == "timeout" and run["status"] == "failed"
    # the figures and the record cope with a study without a finished trial
    assert all(path.is_file() for path in plot_study(directory))
    text = write_record(directory).read_text()
    assert "no trial finished" in text and "timeout 3" in text
    with pytest.raises(ValueError, match="finished"):
        repeat(directory)


def test_a_loss_which_diverges_is_a_nan_failure(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path
) -> None:
    text = (
        'name = "diverge"\ngoal = "g"\n[budget]\ntrials = 1\n'
        '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e120\nhigh = 1e130\n'
    )
    directory = run_study(
        small_config, tiny, read_tuning_config(_write(tmp_path / "diverge.toml", text)), "b_simple_nn"
    )
    assert read_study(directory)["trials"][0]["failure"] == "nan"


@pytest.mark.parametrize("variant", ["d_neural_ode", "e_latent_ode"])
def test_study_of_a_variant_with_a_solver(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path, variant: str
) -> None:
    """The trial records the solver steps and the self-consistency; a step limit is a failure."""
    tuning = _study(tmp_path, trials=2)
    directory = run_study(small_config, tiny, tuning, variant)
    assert directory.parent.name == variant
    study = read_study(directory)
    assert [trial["status"] for trial in study["trials"]] == ["ok", "ok"]
    for trial in study["trials"]:
        assert trial["solver_steps"]["max"] >= trial["solver_steps"]["mean"] > 0
        assert trial["self_consistency"] >= 0
    numerics = check_numerics(directory / "trial-000")
    assert numerics["strict_steps"]["mean"] >= numerics["steps"]["mean"]
    assert set(numerics["difference"]) == {"Agut", "C", "E", "Aelim"} and numerics["max_difference"] >= max(
        numerics["difference"].values()
    )
    assert "- Solver: up to" in write_record(directory).read_text()

    limited = override_data_config(small_config, {"numerics.max_steps": 1})
    failed = read_study(run_study(limited, tiny, _study(tmp_path, trials=1), variant))
    assert failed["trials"][0]["failure"] == "step_limit"


def test_the_tolerances_of_a_trial_are_a_quantity_of_the_data_file(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path
) -> None:
    """A study of the numerics overrides `[numerics]` of the data file, which the model of the trial reads."""
    text = (
        'name = "numerics"\ngoal = "g"\n[budget]\ntrials_per_cell = 1\n[decision]\nself_consistency = 5.0\n'
        '[[arms]]\nname = "loose"\n"numerics.rtol" = 1e-2\n'
        '[[arms]]\nname = "strict"\n"numerics.rtol" = 1e-5\n'
        '[fixed]\n"training.select" = "mse"\n"numerics.max_steps" = 8192\n'
    )
    directory = run_study(
        small_config, tiny, read_tuning_config(_write(tmp_path / "numerics.toml", text)), "d_neural_ode"
    )
    for trial in read_study(directory)["trials"]:
        run = directory / f"trial-{trial['trial']:03d}"
        data = read_data_config(run / "data.toml")
        assert data.numerics.rtol == trial["values"]["numerics.rtol"]
        assert (data.numerics.atol, data.numerics.max_steps) == (small_config.numerics.atol, 8192)
        assert load(run)[3].predictor.solver == data.numerics.solver
    # the tolerances differ between the trials, the network file does not carry them
    rtols = {read_data_config(directory / f"trial-{i:03d}" / "data.toml").numerics.rtol for i in range(2)}
    assert len(rtols) == 2
    # the record decides by self-consistency and the solver steps
    record = write_record(directory).read_text()
    assert "Solver setting (decided by self-consistency at most 5 of the scale" in record
    assert "  - loose:" in record and "  - strict:" in record and record.count("(chosen)") == 1


def test_the_simple_nn_has_no_solver(small_config: DataConfig, tiny: LearningConfig, tmp_path: Path) -> None:
    directory = run_study(small_config, tiny, _study(tmp_path, trials=1), "b_simple_nn")
    assert check_numerics(directory / "trial-000") is None


def test_a_study_is_checked_before_its_first_trial(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path, runs: Path
) -> None:
    text = (
        'name = "bad"\ngoal = "g"\n[budget]\ntrials = 2\n'
        '[space."network.activation"]\nrole = "nuisance"\nkind = "choice"\nvalues = ["tanh", "sine"]\n'
    )
    with pytest.raises(ConfigError, match="activation"):
        run_study(small_config, tiny, read_tuning_config(_write(tmp_path / "bad.toml", text)), "b_simple_nn")
    assert not list(runs.glob("**/studies"))


def test_the_rounds_of_the_repository_apply_to_the_variants_which_declare_their_quantities() -> None:
    """The numerics round is for the variants with a solver, the other rounds for every trained variant."""
    rounds = {config.name: config for config in read_tuning_rounds(CONFIGS / "tuning.toml")}
    first, *others = rounds
    assert first.endswith("numerics") and len(others) == 3
    solver = {"d_neural_ode", "e_latent_ode"}
    for variant in ("b_simple_nn", "c_spline", "d_neural_ode", "e_latent_ode"):
        assert round_applies(rounds[first], variant) == (variant in solver)
        assert all(round_applies(rounds[name], variant) for name in others)
