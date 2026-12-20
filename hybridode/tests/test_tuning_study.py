"""The tuning layer: search space, sampler, studies with their failures, repetition, figures and record."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from hybridode.data.config import ConfigError, DataConfig, override_data_config, read_data_config
from hybridode.setup.config import LearningConfig, override_learning_config, read_learning_config
from hybridode.setup.load import load
from hybridode.tuning.numerics import check_numerics
from hybridode.tuning.record import write_record
from hybridode.tuning.repeat import repeat
from hybridode.tuning.space import Parameter, TuningConfig, override_budget, read_tuning_config, sample
from hybridode.tuning.study import best_trial, classify, failures, read_study, run_study
from hybridode.tuning.study_plots import plot_study

from .conftest import CONFIGS

TUNING = CONFIGS / "tuning"


def _config(trials: int = 8, **fixed: object) -> TuningConfig:
    space = (
        Parameter("training.learning_rate", "nuisance", "log", low=1e-4, high=1e-1),
        Parameter("training.warmup", "scientific", "float", low=0.0, high=0.2),
        Parameter("network.width", "scientific", "int", low=8, high=64),
        Parameter("training.horizons", "scientific", "choice", values=([1.0], [0.5, 1.0])),
    )
    return TuningConfig("test", "a goal", trials, None, 3, space, fixed)


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


@pytest.mark.parametrize("name", sorted(path.stem for path in TUNING.glob("*.toml")))
def test_tuning_of_the_repository(name: str) -> None:
    config = read_tuning_config(TUNING / f"{name}.toml")
    assert config.name == name and config.space and config.goal


def test_sampler() -> None:
    config = _config()
    points = sample(config)
    assert points == sample(config) and len(points) == 8
    # the first trials do not depend on the budget: a study can be extended
    assert sample(replace(config, trials=3)) == points[:3]
    assert sample(replace(config, trials=1)) == points[:1]
    assert sample(replace(config, sampler_seed=4)) != points
    for point in points:
        assert 1e-4 <= point["training.learning_rate"] <= 1e-1
        assert 0.0 <= point["training.warmup"] <= 0.2
        assert isinstance(point["network.width"], int) and 8 <= point["network.width"] <= 64
        assert point["training.horizons"] in ([1.0], [0.5, 1.0])
    # evenly spread: the learning rates cover the decades, one eighth of the points in each of 8 bins
    rates = sorted(point["training.learning_rate"] for point in points)
    assert rates[0] < 3e-4 and rates[-1] > 3e-2
    assert {point["training.horizons"][0] for point in points} == {1.0, 0.5}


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
    base = read_tuning_config(CONFIGS / "tuning" / "capacity.toml")
    quick = override_budget(base, trials=3, time_limit=60)
    assert (quick.trials, quick.time_limit) == (3, 60.0)
    assert quick.space == base.space and quick.fixed == base.fixed and quick.sampler_seed == base.sampler_seed
    assert "# seconds of one trial" in quick.text and "trials = 3" in quick.text
    # the trials of a smaller budget are the first of the larger one
    assert sample(quick) == sample(base)[:3]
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
        '[fixed]\n"training.select" = "mse"\n'
    )
    budget_text = "\n".join(f"{key} = {value}" for key, value in {"trials": 3, **budget}.items())
    return read_tuning_config(
        _write(tmp_path / "study.toml", f'name = "tiny"\ngoal = "a test"\n[budget]\n{budget_text}\n{space}')
    )


def test_study(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path, drawn: dict[str, Figure]
) -> None:
    """A study of the SimpleNN-Surrogate: trials, files, figures, repetition and record."""
    tuning = _study(tmp_path, time_limit=600)
    directory = run_study(small_config, tiny, tuning)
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
        assert run["checkpoint"]["criterion"] == "mse"
        # the configuration which was run is in the trial
        learning = read_learning_config(directory / f"trial-{i:03d}" / "network.toml")
        assert learning.training.learning_rate == points[i]["training.learning_rate"]
        assert learning.network.width == points[i]["network.width"] and learning.training.select == "mse"
    assert failures(study) == {"nan": 0, "step_limit": 0, "timeout": 0}
    best = best_trial(study)
    assert best["select_loss"] == min(trial["select_loss"] for trial in study["trials"])

    figures = plot_study(directory)
    assert {path.name for path in figures} == {
        "axis-training.learning_rate.png",
        "axis-network.width.png",
        "learning-curves.png",
    }
    assert all(path.is_file() for path in figures)
    # a point for every finished trial in the figure of a quantity, a panel for every trial in the curves
    done = [trial for trial in study["trials"] if trial["status"] == "ok"]
    assert len(drawn["axis-network.width.png"].axes[0].collections[0].get_offsets()) == len(done)
    panels = [axis for axis in drawn["learning-curves.png"].axes if axis.get_visible()]
    assert len(panels) == len(study["trials"])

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

    text = write_record(directory, "adopt").read_text()
    assert "Verdict: **adopt**" in text and "2 seeds of trial" in text
    assert "`training.learning_rate` (nuisance, 0.001 to 0.03): 0.003 ->" in text
    assert "Failed trials: 0 of 3" in text and "`training.select` = mse (was (default))" in text
    assert len(text.splitlines()) <= 20
    with pytest.raises(ValueError, match="verdict"):
        write_record(directory, "maybe")


def test_failed_trials_are_classified_and_counted(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path
) -> None:
    """A time limit of zero fails every trial at its first evaluation; the study goes on and counts them."""
    directory = run_study(small_config, tiny, _study(tmp_path, time_limit=0))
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
        '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e8\nhigh = 1e9\n'
    )
    directory = run_study(small_config, tiny, read_tuning_config(_write(tmp_path / "diverge.toml", text)))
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
    assert set(numerics["difference"]) == {"C", "E", "Aelim"} and numerics["max_difference"] >= max(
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
        'name = "numerics"\ngoal = "g"\n[budget]\ntrials = 2\n'
        '[space."numerics.rtol"]\nrole = "scientific"\nkind = "log"\nlow = 1e-5\nhigh = 1e-2\n'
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
        assert load(run)[3].network.solver == data.numerics.solver
    # the tolerances differ between the trials, the network file does not carry them
    rtols = {read_data_config(directory / f"trial-{i:03d}" / "data.toml").numerics.rtol for i in range(2)}
    assert len(rtols) == 2


def test_the_simple_nn_has_no_solver(small_config: DataConfig, tiny: LearningConfig, tmp_path: Path) -> None:
    directory = run_study(small_config, tiny, _study(tmp_path, trials=1))
    assert check_numerics(directory / "trial-000") is None


def test_a_study_is_checked_before_its_first_trial(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path, runs: Path
) -> None:
    text = (
        'name = "bad"\ngoal = "g"\n[budget]\ntrials = 2\n'
        '[space."network.activation"]\nrole = "nuisance"\nkind = "choice"\nvalues = ["tanh", "sine"]\n'
    )
    with pytest.raises(ConfigError, match="activation"):
        run_study(small_config, tiny, read_tuning_config(_write(tmp_path / "bad.toml", text)))
    assert not list(runs.glob("**/studies"))
