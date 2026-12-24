"""Where the files of a run go and how they are read back: folders, loading and the command line."""

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from hybridode.cli import main
from hybridode.data.config import ConfigError, DataConfig, read_data_config
from hybridode.data.io import dataset, dataset_path, runs_dir
from hybridode.evaluation.evaluate import evaluate
from hybridode.setup.config import LearningConfig
from hybridode.setup.io.load import load
from hybridode.setup.io.runs import commit
from hybridode.tuning.diagnostics import diagnose
from hybridode.tuning.train import train

from .conftest import ABSORPTION_SBML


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


def test_diagnose_from_saved_weights(run: Path) -> None:
    """The weights file is the trained model: the diagnosis of a run can be repeated."""
    first = json.loads((run / "metrics.json").read_text())
    for name in ("metrics.json", "learning.png"):
        (run / name).unlink()
    assert diagnose(run) == first
    assert (run / "learning.png").is_file()


def test_command_line(
    small_data: Path, small_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["generate", str(small_data)])
    assert len(list((runs / "datasets").glob("*/dataset.npz"))) == 1
    main(["train", str(small_data), str(small_network)])
    assert "r2_truth" in capsys.readouterr().out
    (run,) = (runs / "absorption" / "network" / "b_simple_nn").iterdir()
    main(["evaluate", str(run)])
    assert "r2_truth" in capsys.readouterr().out


def test_run_of_a_variant_which_no_longer_exists_is_not_loaded(run: Path) -> None:
    """The loader has no way for old run directories: a variant which does not exist is an error."""
    record = json.loads((run / "run.json").read_text())
    record["variant"] = "simple_nn"
    (run / "run.json").write_text(json.dumps(record))
    with pytest.raises(ConfigError, match="variant must be one of"):
        load(run)


def test_command_line_variant(
    small_data: Path, small_network: Path, runs: Path, capsys: pytest.CaptureFixture
) -> None:
    main(["train", str(small_data), str(small_network), "--variant", "c_spline"])
    (run,) = (runs / "absorption" / "network" / "c_spline").iterdir()
    assert json.loads((run / "run.json").read_text())["variant"] == "c_spline"
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["train", str(small_data), str(small_network), "--variant", "curve"])
    assert "invalid choice: 'curve'" in capsys.readouterr().err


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
    run = train(read_data_config(path), small_learning, variant="b_simple_nn")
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
