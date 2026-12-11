"""The SimpleNN-Surrogate from the configuration to the evaluated run, and where its files go."""

import json
from pathlib import Path

import numpy as np
import pytest

from hybridode import simple_nn_surrogate
from hybridode.cli import main
from hybridode.config import DataConfig, LearningConfig, read_learning_config
from hybridode.runs import commit, dataset_path, runs_dir

from .conftest import write_network


@pytest.fixture
def run(small_config: DataConfig, small_learning: LearningConfig) -> Path:
    return simple_nn_surrogate.train(small_config, small_learning)


def test_runs_directory(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert runs_dir() == runs
    monkeypatch.delenv("HYBRIDODE_RUNS")
    assert runs_dir() == Path.home() / ".cache" / "hybridode" / "runs"


def test_commit() -> None:
    head, dirty = commit()
    assert len(head) == 40 and isinstance(dirty, bool)


def test_dataset_is_generated_once(small_config: DataConfig, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    first = simple_nn_surrogate.dataset(small_config)
    assert dataset_path(small_config).is_file() and "generating" in caplog.text
    caplog.clear()
    second = simple_nn_surrogate.dataset(small_config)
    assert "generating" not in caplog.text
    np.testing.assert_array_equal(first.y, second.y)


def test_run(run: Path, runs: Path, small_config: DataConfig, small_learning: LearningConfig) -> None:
    """A run holds everything which produced it and what it produced."""
    assert run.parent == runs / small_config.name / small_learning.name / "pointwise"
    assert json.loads((run / "run.json").read_text())["output"] == "pointwise"
    files = {path.name for path in run.iterdir()}
    assert files == {
        "data.toml",
        "network.toml",
        "run.json",
        "weights.eqx",
        "log.csv",
        "metrics.json",
        "fits.png",
        "parity.png",
        "learning.png",
    }
    assert (run / "data.toml").read_text() == small_config.text
    assert (run / "network.toml").read_text() == small_learning.text
    record = json.loads((run / "run.json").read_text())
    assert run.name.endswith(record["commit"][:7]) and record["seed"] == small_config.seed
    assert (record["data"], record["network"]) == (small_config.name, small_learning.name)
    assert (runs / record["dataset"]).is_file()
    assert set(record["packages"]) >= {"hybridode", "sbml2jax", "jax", "equinox", "optax"}


def test_network_learns_the_panel(run: Path) -> None:
    """Validation patients, which the training has not seen, are predicted."""
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["n_train"] == 36 and metrics["n_valid"] == 12
    for part in ("train", "valid"):
        for name in ("C", "E"):
            assert metrics["observables"][part][name]["r2_truth"] > 0.9, (part, name)
    assert set(metrics["error_model"]["C"]) == {
        "proportional",
        "proportional_data",
        "additive",
        "additive_data",
    }


def test_evaluate_from_saved_weights(run: Path) -> None:
    """The weights file is the trained model: the evaluation of a run can be repeated."""
    first = json.loads((run / "metrics.json").read_text())
    for name in ("metrics.json", "fits.png"):
        (run / name).unlink()
    assert simple_nn_surrogate.evaluate(run) == first
    assert (run / "fits.png").is_file()


def test_command_line(
    small_data: Path, small_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["generate", str(small_data)])
    assert len(list((runs / "datasets").glob("*/dataset.npz"))) == 1
    main(["train", str(small_data), str(small_network)])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "mlp_small" / "pointwise").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out


def test_training_seed(small_config: DataConfig, small_learning: LearningConfig, tmp_path: Path) -> None:
    """A seed of the network file changes the initial weights, not the data."""
    path = Path(tmp_path) / "seeded.toml"
    path.write_text(small_learning.text + "\nseed = 7\n")
    seeded = read_learning_config(path)
    panel = simple_nn_surrogate.dataset(small_config)
    first = simple_nn_surrogate.build(small_config, small_learning, panel).network.network.layers[0].weight
    second = simple_nn_surrogate.build(small_config, seeded, panel).network.network.layers[0].weight
    assert not np.allclose(first, second)
    assert simple_nn_surrogate.training_seed(small_config, small_learning) == small_config.seed
    assert simple_nn_surrogate.training_seed(small_config, seeded) == 7


def test_mean_squared_error_loss(small_config: DataConfig, tmp_path: Path) -> None:
    """With the mean squared error the network learns the panel, the error model is not trained."""
    path = write_network(tmp_path, loss='"mse"', adam_steps=300, lbfgs_steps=20, eval_every=50, batch_size=16)
    run = simple_nn_surrogate.train(small_config, read_learning_config(path))
    metrics = json.loads((run / "metrics.json").read_text())
    for name in ("C", "E"):
        assert metrics["observables"]["valid"][name]["r2_truth"] > 0.9, name
        assert metrics["error_model"][name]["proportional"] == pytest.approx(0.05)


@pytest.mark.parametrize("output", ["grid", "grid_interpol"])
def test_curve_run(small_config: DataConfig, small_learning: LearningConfig, runs: Path, output: str) -> None:
    """Training, saving, loading and evaluating a run of the forms which give a whole curve."""
    run = simple_nn_surrogate.train(small_config, small_learning, output=output)
    assert run.parent == runs / small_config.name / small_learning.name / output
    assert json.loads((run / "run.json").read_text())["output"] == output
    metrics = json.loads((run / "metrics.json").read_text())
    for name in ("C", "E"):
        assert metrics["observables"]["valid"][name]["r2_truth"] > 0.9, name
    assert simple_nn_surrogate.load(run)[3].network.output == output
    (run / "metrics.json").unlink()
    assert simple_nn_surrogate.evaluate(run) == metrics


def test_run_without_output_form_is_pointwise(run: Path) -> None:
    """Runs of earlier versions have no output form in `run.json`."""
    first = json.loads((run / "metrics.json").read_text())
    record = json.loads((run / "run.json").read_text())
    del record["output"]
    (run / "run.json").write_text(json.dumps(record))
    assert simple_nn_surrogate.load(run)[3].network.output == "pointwise"
    assert simple_nn_surrogate.evaluate(run) == first


def test_command_line_output_form(
    small_data: Path, small_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["train", str(small_data), str(small_network), "--output", "grid"])
    (run,) = (runs / "absorption" / "mlp_small" / "grid").iterdir()
    assert json.loads((run / "run.json").read_text())["output"] == "grid"
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["train", str(small_data), str(small_network), "--output", "curve"])
    assert "invalid choice: 'curve'" in capsys.readouterr().err
