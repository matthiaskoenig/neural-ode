"""The SimpleNN-Surrogate from the configuration to the evaluated run, and where its files go."""

import json
import os
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hybridode.cli import main
from hybridode.data.config import ConfigError, DataConfig, read_data_config
from hybridode.data.io import dataset, dataset_path, runs_dir, save_panel
from hybridode.evaluation.evaluate import evaluate
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.setup.load import load
from hybridode.setup.runs import commit
from hybridode.setup.variants.b_simple_nn import build
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.seeds import training_seed
from hybridode.tuning.train import train

from .conftest import ABSORPTION_SBML, write_network


@pytest.fixture
def run(small_config: DataConfig, small_learning: LearningConfig) -> Path:
    return train(small_config, small_learning)


def test_runs_directory(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert runs_dir() == runs
    monkeypatch.delenv("HYBRIDODE_RUNS")
    assert runs_dir() == Path.home() / ".cache" / "hybridode" / "runs"


def test_commit() -> None:
    head, dirty = commit()
    assert len(head) == 40 and isinstance(dirty, bool)


def test_dataset_is_generated_once(small_config: DataConfig, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    first = dataset(small_config)
    assert dataset_path(small_config).is_file() and "generating" in caplog.text
    caplog.clear()
    second = dataset(small_config)
    assert "generating" not in caplog.text
    np.testing.assert_array_equal(first.y, second.y)


def test_run(run: Path, runs: Path, small_config: DataConfig, small_learning: LearningConfig) -> None:
    """A run holds everything which produced it and what it produced."""
    assert run.parent == runs / small_config.name / small_learning.name / "b_simple_nn"
    assert json.loads((run / "run.json").read_text())["variant"] == "b_simple_nn"
    files = {path.name for path in run.iterdir()}
    assert files == {
        "data.toml",
        "network.toml",
        "run.json",
        "weights.eqx",
        "log.csv",
        "metrics.json",
        "learning.png",
    }
    assert (run / "data.toml").read_text() == small_config.text
    assert (run / "network.toml").read_text() == small_learning.text
    record = json.loads((run / "run.json").read_text())
    assert run.name.endswith(record["commit"][:7]) and record["seed"] == small_config.seed
    assert (record["data"], record["network"]) == (small_config.name, small_learning.name)
    assert (runs / record["dataset"]).is_file()
    assert set(record["packages"]) >= {"hybridode", "sbml2jax", "jax", "equinox", "optax"}
    # what the choice of the checkpoint and the split were
    assert record["subjects"] == {"train": 28, "valid": 10, "test": 10}
    assert record["checkpoint"]["chosen_on"] == "valid"
    log = (run / "log.csv").read_text().splitlines()[1:]
    assert str(record["checkpoint"]["step"]) in {line.split(",")[0] for line in log}


def test_network_learns_the_panel(run: Path) -> None:
    """Validation patients, which the training has not seen, are predicted."""
    metrics = json.loads((run / "metrics.json").read_text())
    assert (metrics["train"]["n_subjects"], metrics["valid"]["n_subjects"]) == (28, 10)
    assert "test" not in metrics
    for part in ("train", "valid"):
        assert metrics[part]["split"] == part
        for name in ("C", "E"):
            assert metrics[part]["observables"][name]["r2_truth"] > 0.9, (part, name)
    assert set(metrics["error_model"]["C"]) == {
        "proportional",
        "proportional_data",
        "additive",
        "additive_data",
    }


def test_diagnose_from_saved_weights(run: Path) -> None:
    """The weights file is the trained model: the diagnosis of a run can be repeated."""
    first = json.loads((run / "metrics.json").read_text())
    for name in ("metrics.json", "learning.png"):
        (run / name).unlink()
    assert diagnose(run) == first
    assert (run / "learning.png").is_file()


def test_evaluate_on_the_test_patients(run: Path) -> None:
    """The final evaluation adds the test patients to the metrics and writes their figures."""
    first = json.loads((run / "metrics.json").read_text())
    test = evaluate(run)
    assert (test["split"], test["n_subjects"]) == ("test", 10)
    assert all(test["observables"][name]["r2_truth"] > 0.9 for name in ("C", "E"))
    metrics = json.loads((run / "metrics.json").read_text())
    # compared as text, because a measure which does not apply is nan, which is not equal to itself
    assert json.dumps(metrics["test"], sort_keys=True) == json.dumps(test, sort_keys=True)
    assert {part: metrics[part] for part in ("train", "valid", "error_model", "gap")} == first
    # the tables are the format of the mechanistic baseline: a row per part of the split, measured points
    table = (run / "metrics.tsv").read_text(encoding="utf-8").splitlines()
    assert [row.split("\t")[0] for row in table] == ["kind", "training", "validation", "test"]
    assert {"RMSE", "RMSE_w", "GMFE", "AIC", "AIC_sd", "RMSE_truth"} <= set(table[0].split("\t"))
    assert {"aic", "aic_fit", "aic_sd", "bic_sd"} <= set(metrics["evaluation"]["information"])
    assert {
        "test_fits.png",
        "curve_parity.png",
        "goodness_of_fit.png",
        "bland_altman.png",
        "residual_boxplot.png",
        "curves.png",
        "error_over_time.png",
        "error_by_input.png",
        "calibration.png",
        "pkpd_parity.png",
        "extremes.png",
        "scans.png",
        "metrics.tsv",
        "metrics_observables.tsv",
        "metrics_mappings.tsv",
        "report.md",
    } <= {path.name for path in run.iterdir()}


def test_evaluation_report(run: Path, small_config: DataConfig) -> None:
    """The evaluation measures every split in one format and writes a report with the definitions."""
    test = evaluate(run)
    metrics = json.loads((run / "metrics.json").read_text())
    for part in ("train", "valid"):
        assert metrics["evaluation"][part]["split"] == part
    for split in (test, metrics["evaluation"]["train"], metrics["evaluation"]["valid"]):
        for name in ("C", "E"):
            values = split["observables"][name]
            assert {
                "mae_data",
                "fold",
                "coverage_1sd",
                "auc_rel_error",
                "cmax_rel_error",
                "tmax_error",
            } <= set(values)
            assert {"negative_share", "nll", "rmse_data_oracle", "skill_data"} <= set(values)
            assert {"rmse_curve", "r2_curve", "nrmse_curve", "mae_curve"} <= set(values)
            # nothing beats the model which generated the data on the data, up to the noise of the sample
            assert values["skill_data"] < 0.05
    # the normalized error relates to the spread of the population, the same number in every part of the split
    for name in ("C", "E"):
        stds = {
            split["observables"][name]["truth_std"]
            for split in (test, *(metrics["evaluation"][p] for p in ("train", "valid")))
        }
        assert len(stds) == 1
        values = metrics["valid"]["observables"][name]
        assert values["nrmse_truth"] == pytest.approx(values["rmse_truth"] / stds.pop())
    information = metrics["evaluation"]["information"]
    assert information["n_subjects"] == 28 and information["k"] > 100
    assert information["aic"] == pytest.approx(2 * information["k"] - 2 * information["log_likelihood"])
    assert set(information["error_model"]) == set(small_config.observables) and information["floors"]["C"] > 0
    text = (run / "report.md").read_text()
    for part in (
        "## C",
        "## E",
        "## Information criteria",
        "## Definitions",
        "does not hold",
        "## Structure of the prediction",
        "hidden state",
        "Left out on purpose",
        "| train (optimistic) | valid (optimistic) | test |",
    ):
        assert part in text
    assert "optimistic" in text
    parts = (metrics["evaluation"]["train"], metrics["evaluation"]["valid"], test)
    assert [split["optimistic"] for split in parts] == [True, True, False]
    # the checks of the structure apply where they can: the concentration is zero at the dose, and the
    # amount eliminated is cumulative, so only it has the row of the decrease in the report
    for name in ("C", "E"):
        assert {"before_dose_share", "decrease_share"} <= set(test["observables"][name])
    assert 0 <= test["observables"]["C"]["before_dose_share"] <= 1
    assert "share of patients with a prediction above the floor at the dose" in text
    assert "share of patients whose cumulative amount decreases" in text
    assert np.isfinite(test["observables"]["Aelim"]["decrease_share"])
    assert "decrease_share" not in test["observables"]["C"] or np.isnan(
        test["observables"]["C"]["decrease_share"]
    )


def test_training_does_not_touch_the_test_patients(
    small_config: DataConfig, small_learning: LearningConfig
) -> None:
    """The measurements of the test patients are not finite, and still the training and the diagnosis are."""
    panel = dataset(small_config)
    test = panel.split == "test"
    y, y_clean = panel.y.copy(), panel.y_clean.copy()
    y[test], y_clean[test] = np.nan, np.nan
    save_panel(dataset_path(small_config), replace(panel, y=y, y_clean=y_clean))
    run = train(small_config, small_learning)
    metrics = json.loads((run / "metrics.json").read_text())
    for part in ("train", "valid"):
        assert np.isfinite(metrics[part]["observables"]["C"]["rmse_truth"])
    assert np.isnan(evaluate(run)["observables"]["C"]["rmse_truth"])


def test_command_line(
    small_data: Path, small_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["generate", str(small_data)])
    assert len(list((runs / "datasets").glob("*/dataset.npz"))) == 1
    main(["train", str(small_data), str(small_network)])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "mlp_32x2_nll" / "b_simple_nn").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out


def test_training_seed(small_config: DataConfig, small_learning: LearningConfig, tmp_path: Path) -> None:
    """A seed of the network file changes the initial weights, not the data."""
    path = Path(tmp_path) / "seeded.toml"
    path.write_text(small_learning.text + "\nseed = 7\n")
    seeded = read_learning_config(path)
    panel = dataset(small_config)
    first = build(small_config, small_learning, panel).network.network.layers[0].weight
    second = build(small_config, seeded, panel).network.network.layers[0].weight
    assert not np.allclose(first, second)
    assert training_seed(small_config, small_learning) == small_config.seed
    assert training_seed(small_config, seeded) == 7


def test_mean_squared_error_loss(small_config: DataConfig, tmp_path: Path) -> None:
    """With the mean squared error the network learns the panel, the error model is not trained."""
    path = write_network(tmp_path, loss='"mse"', adam_steps=300, lbfgs_steps=20, eval_every=50, batch_size=16)
    run = train(small_config, read_learning_config(path))
    metrics = json.loads((run / "metrics.json").read_text())
    for name in ("C", "E"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.9, name
        assert metrics["error_model"][name]["proportional"] == pytest.approx(0.05)


def test_curve_run(small_config: DataConfig, small_learning: LearningConfig, runs: Path) -> None:
    """Training, saving, loading and evaluating a run of variant C, which gives a whole curve."""
    output = "c_spline"
    run = train(small_config, small_learning, variant=output)
    assert run.parent == runs / small_config.name / small_learning.name / output
    assert json.loads((run / "run.json").read_text())["variant"] == output
    metrics = json.loads((run / "metrics.json").read_text())
    for name in ("C", "E"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.9, name
    assert load(run)[3].network.output == output
    (run / "metrics.json").unlink()
    assert diagnose(run) == metrics
    assert evaluate(run)["n_subjects"] == 10


def test_run_of_an_old_variant_is_not_loaded(run: Path) -> None:
    """A run of an earlier version has a variant which no longer exists, or none: it stays below the runs."""
    for old in ("simple_nn", None):
        record = json.loads((run / "run.json").read_text())
        record.pop("variant", None)
        if old is not None:
            record["variant"] = old
        (run / "run.json").write_text(json.dumps(record))
        with pytest.raises(ConfigError, match="variant must be one of"):
            load(run)


def test_command_line_variant(
    small_data: Path, small_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["train", str(small_data), str(small_network), "--variant", "c_spline"])
    (run,) = (runs / "absorption" / "mlp_32x2_nll" / "c_spline").iterdir()
    assert json.loads((run / "run.json").read_text())["variant"] == "c_spline"
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["train", str(small_data), str(small_network), "--variant", "curve"])
    assert "invalid choice: 'curve'" in capsys.readouterr().err


def test_knobs_of_the_tuning(small_config: DataConfig, small_learning: LearningConfig) -> None:
    """Fixed noise, selection by the standardized error, weights, warmup and the log loss in one run."""
    training = replace(
        small_learning.training,
        select="mse",
        noise="fixed",
        warmup=0.1,
        weights={"C": 2.0},
    )
    run = train(small_config, replace(small_learning, training=training))
    metrics = json.loads((run / "metrics.json").read_text())
    # the error model is the noise of the data, and was not trained
    for name, observable in small_config.observables.items():
        assert metrics["error_model"][name]["proportional"] == pytest.approx(
            observable.proportional, rel=1e-6
        )
        assert metrics["error_model"][name]["additive"] == pytest.approx(observable.additive, rel=1e-6)
    checkpoint = json.loads((run / "run.json").read_text())["checkpoint"]
    assert checkpoint["criterion"] == "mse"
    # the log has the selection loss and the gradient norm; the checkpoint has the lowest of the last
    header, *rows = (run / "log.csv").read_text().splitlines()
    assert header == "step,phase,train,valid,select,grad_norm"
    selected = {int(row.split(",")[0]): float(row.split(",")[4]) for row in rows}
    assert checkpoint["select_loss"] == pytest.approx(min(selected.values()))
    # the gap between the validation and the training patients
    assert set(metrics["gap"]["nrmse_truth"]) == set(small_config.observables) and np.isfinite(
        metrics["gap"]["loss"]
    )
    for name in ("C", "E"):
        assert metrics["valid"]["observables"][name]["r2_truth"] > 0.8, name


def test_logarithmic_loss(small_config: DataConfig, small_learning: LearningConfig) -> None:
    """The loss on the logarithms trains the network too, with the late concentrations counting more."""
    run = train(
        small_config, replace(small_learning, training=replace(small_learning.training, loss="mse_log"))
    )
    rows = (run / "log.csv").read_text().splitlines()[1:]
    valid = [float(row.split(",")[3]) for row in rows]
    assert np.isfinite(valid).all() and min(valid) < 0.5 * valid[0]
    metrics = json.loads((run / "metrics.json").read_text())
    # three outputs on the small step budget: the validation loss halves, the concentration is fitted
    assert metrics["valid"]["observables"]["C"]["r2_truth"] > 0.3


def test_weights_name_observables_of_the_data(
    small_config: DataConfig, small_learning: LearningConfig
) -> None:
    training = replace(small_learning.training, weights={"nothing": 2.0})
    with pytest.raises(ConfigError, match="nothing"):
        train(small_config, replace(small_learning, training=training))


def test_diagnosis_and_evaluation_do_not_need_the_model_file(
    small_data: Path, small_learning: LearningConfig, tmp_path: Path
) -> None:
    """The copy of the data file in a run has a path to the model relative to another directory."""
    directory = tmp_path / "configs" / "data"
    directory.mkdir(parents=True)
    relative = os.path.relpath(ABSORPTION_SBML, directory).replace("\\", "/")
    text = re.sub(r"^path = .*$", f'path = "{relative}"', small_data.read_text(), flags=re.MULTILINE)
    path = directory / "absorption.toml"
    path.write_text(text)
    run = train(read_data_config(path), small_learning)
    assert diagnose(run)["valid"]["split"] == "valid"
    assert evaluate(run)["split"] == "test"
    # the scans against the mechanistic model find the file where the run recorded it
    assert (run / "scans.png").is_file()
    # without that record the evaluation goes on and leaves the scans out
    record = json.loads((run / "run.json").read_text())
    del record["model_path"]
    (run / "run.json").write_text(json.dumps(record))
    (run / "scans.png").unlink()
    assert evaluate(run)["split"] == "test" and not (run / "scans.png").exists()
