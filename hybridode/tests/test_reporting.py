"""The summary report of a variant: what the tuning and the evaluation computed, in one folder."""

import json
import shutil
import subprocess
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from hybridode.data.config import DataConfig
from hybridode.data.io import runs_dir
from hybridode.evaluation.evaluate import evaluate
from hybridode.reporting import summary_report
from hybridode.reporting.summary_report import REPORTS_ENV, combine_reports, reports_dir, write_report
from hybridode.setup.config import LearningConfig, override_learning_config
from hybridode.tuning.learning_curve import learning_curve
from hybridode.tuning.record import write_record
from hybridode.tuning.repeat import repeat
from hybridode.tuning.space import read_tuning_config
from hybridode.tuning.study import run_study
from hybridode.tuning.study_plots import plot_study
from hybridode.tuning.train import train

TUNING = (
    'name = "tiny"\ngoal = "a test"\n[budget]\ntrials = 2\ntime_limit = 600\n'
    '[space."training.learning_rate"]\nrole = "nuisance"\nkind = "log"\nlow = 1e-3\nhigh = 3e-2\n'
    '[fixed]\n"training.select" = "mse"\n'
)


def _clock(second: int = 0) -> type[datetime]:
    """A clock which stands at a fixed time, so that a second report gets the name of the first."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ARG003
            return cls(2026, 1, 1, 12, 0, second).astimezone()

    return Clock


@pytest.fixture(scope="module")
def tiny(small_learning: LearningConfig) -> LearningConfig:
    return override_learning_config(
        small_learning,
        {
            "training.adam_steps": 40,
            "training.lbfgs_steps": 3,
            "training.eval_every": 20,
            "training.batch_size": 16,
        },
    )


def _final_runs(small_config: DataConfig, learning: LearningConfig) -> list[Path]:
    runs = []
    for seed in (1000, 1001):
        runs.append(train(small_config, replace(learning, training=replace(learning.training, seed=seed))))
        evaluate(runs[-1])
    return runs


def test_reports_folder_is_ignored_by_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reports are generated files: the folder of the module is in the `.gitignore`."""
    monkeypatch.delenv(REPORTS_ENV)
    folder = reports_dir()
    if shutil.which("git") is None or folder.name != ".reports":
        pytest.skip("needs git and the source tree of the module")
    probe = folder / "absorption--mlp--b_simple_nn--20260101-000000.md"
    status = subprocess.run(
        ["git", "-C", str(folder.parent), "check-ignore", "-q", str(probe)],
        capture_output=True,
        check=False,
    ).returncode
    if status == 128:
        pytest.skip("not a git repository")
    assert status == 0, "hybridode/.reports/ is not ignored by git"


def test_report_without_a_study(
    small_config: DataConfig, tiny: LearningConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The evaluation alone: two files in the reports folder, named by data, network, variant and time."""
    monkeypatch.setattr(summary_report, "reports_dir", lambda: tmp_path / "reports")
    monkeypatch.setattr(summary_report, "datetime", _clock())
    runs = _final_runs(small_config, tiny)
    report = write_report(runs)
    name = f"{small_config.name}--{tiny.name}--b_simple_nn--20260101-120000"
    assert report == tmp_path / "reports" / f"{name}.md"
    # the files are flat, named after the report: both documents and the figures of the evaluation
    expected = {f"{name}.json", f"{name}.md"} | {
        f"{name}--{label}.png"
        for label in (
            "splits",
            "goodness-of-fit",
            "bland-altman",
            "residual-boxplot",
            "curves",
            "test-fits",
            "curve-parity",
            "error-over-time",
            "error-by-input",
            "calibration",
            "pkpd-parity",
            "extremes",
            "scans",
            "seed-spread",
        )
    }
    assert {path.name for path in report.parent.iterdir()} == expected
    text = report.read_text()
    for label in ("splits", "test-fits"):
        assert f"]({name}--{label}.png)" in text
    for part in ("train (optimistic)", "valid (optimistic)", "| test |", "### Cost, on the test patients"):
        assert part in text
    assert "## Tuning" not in text and "## Definitions" in text
    document = json.loads(report.with_suffix(".json").read_text())
    assert document["tuning"] is None and document["summary"]["seeds"] == [1000, 1001]
    assert document["data"] == small_config.name
    # no machine is named: the runs are relative to the runs folder
    assert all(not Path(run).is_absolute() for run in document["runs"])
    # a report is never overwritten
    with pytest.raises(FileExistsError):
        write_report(runs)

    # several reports in one: a table of the variants, every report in full with its headings one level lower
    monkeypatch.setattr(summary_report, "datetime", _clock(5))
    other = write_report(runs)
    combined = combine_reports({"form one": report, "form two": other})
    assert combined.name.startswith(f"{small_config.name}--{tiny.name}--all--")
    whole = combined.read_text()
    assert "## Overview, normalized RMSE against the truth on the test patients" in whole
    assert "| form one | 2 |" in whole and "| form two | 2 |" in whole
    assert whole.count("## Summary of b_simple_nn") == 2
    assert f"]({report.stem}--splits.png)" in whole and f"]({other.stem}--splits.png)" in whole
    with pytest.raises(FileExistsError):
        monkeypatch.setattr(summary_report, "datetime", _clock(5))
        combine_reports({"form one": report, "form two": other})
    with pytest.raises(ValueError, match="no report"):
        combine_reports({})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / other.name).write_text(other.read_text())
    with pytest.raises(ValueError, match="2 folders"):
        combine_reports({"form one": report, "form two": elsewhere / other.name})


def test_report_with_a_study(small_config: DataConfig, tiny: LearningConfig, tmp_path: Path) -> None:
    """The study, the repetition of its best trial and the learning curve go into the report."""
    path = tmp_path / "study.toml"
    path.write_text(TUNING)
    study = run_study(small_config, tiny, read_tuning_config(path))
    repeat(study, n_seeds=2)
    learning_curve(study, shares=(0.5, 1.0), n_seeds=1)
    write_record(study)
    plot_study(study)
    runs = _final_runs(small_config, tiny)

    report = write_report(runs, study, tmp_path / "out")
    text = report.read_text()
    for part in (
        "## Tuning",
        "### Record of the study",
        "### Trials, by the selection loss",
        "(best)",
        "### The best trial over seeds",
        "### Learning curve over the amount of data",
        "### Information criteria, training patients",
    ):
        assert part in text, part
    document = json.loads(report.with_suffix(".json").read_text())
    assert document["study"] == str(study.relative_to(runs_dir()))
    assert document["tuning"]["best_trial"] in (0, 1) and len(document["tuning"]["trials"]) == 2
    assert document["tuning"]["repeat"]["select_loss"]["n"] == 2
    assert len(document["tuning"]["learning_curve"]["points"]) == 2
    # the figures of the study and the learning curve over the data lie next to the report and are linked
    stem = report.stem
    for label in ("learning-curves", "learning-curve-data", "axis-training.learning_rate"):
        assert (report.parent / f"{stem}--{label}.png").is_file(), label
        assert f"]({stem}--{label}.png)" in text, label
    # the table of a measure reads mean +- std for the three parts of the split
    row = next(
        line
        for line in text.splitlines()
        if line.startswith("| 2 | RMSE against the truth, measured points |")
    )
    assert row.count("+-") == 3
