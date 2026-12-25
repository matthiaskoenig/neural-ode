"""The reports: the Single-Variant Report of a variant and the Cross-Variant Comparison of several."""

import json
import shutil
import subprocess
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from hybridode.cli import main
from hybridode.data.config import DataConfig
from hybridode.data.io import runs_dir
from hybridode.evaluation.evaluate import evaluate
from hybridode.evaluation.protocol import Seeds, default_protocol
from hybridode.reporting import summary_report
from hybridode.reporting.claims import NOT_ASSESSABLE, NOT_SUPPORTED, SUPPORTED, assess
from hybridode.reporting.comparison import write_comparison
from hybridode.reporting.summary_report import REPORTS_ENV, reports_dir, write_report
from hybridode.setup.config import LearningConfig, override_learning_config
from hybridode.tuning.fitting.run import fit_run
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
SEEDS = (1000, 1001)
SECTIONS = (
    "## 1. Model specification and delta to variant A",
    "## 2. Data regime and provenance",
    "## 3. Tuning summary and diagnostics",
    "## 4. Test-set evaluation and diagnostics",
    "## 5. Synthesis and interpretation",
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


@pytest.fixture
def two_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The protocol of these tests has the two seeds which they train, so that they are no demonstration."""
    protocol = replace(default_protocol(), seeds=Seeds(SEEDS))
    monkeypatch.setattr(summary_report, "default_protocol", lambda: protocol)


def _final_runs(
    small_config: DataConfig, learning: LearningConfig, variant: str = "b_simple_nn"
) -> list[Path]:
    runs = []
    for seed in SEEDS:
        seeded = replace(learning, training=replace(learning.training, seed=seed))
        runs.append(train(small_config, seeded, variant=variant))
        evaluate(runs[-1])
    return runs


def _fit_a(small_data: Path, runs: Path) -> Path:
    main(
        [
            "train",
            str(small_data),
            "--variant",
            "a_mechanistic",
            "--fit",
            "--starts",
            "2",
            "--iterations",
            "30",
        ]
    )
    (run,) = (runs / "absorption" / "a_mechanistic").iterdir()
    evaluate(run)
    return run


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
    """Five sections, the values of every seed, the verdicts and the marks of a demonstration."""
    monkeypatch.setattr(summary_report, "reports_dir", lambda: tmp_path / "reports")
    monkeypatch.setattr(summary_report, "datetime", _clock())
    runs = _final_runs(small_config, tiny)
    # a figure of many observables has further pages, `<name>-02.png` (`page_path`): all are in the report
    shutil.copyfile(runs[0] / "goodness_of_fit.png", runs[0] / "goodness_of_fit-02.png")
    report = write_report(runs)
    name = f"{small_config.name}--{tiny.name}--b_simple_nn--20260101-120000"
    assert report == tmp_path / "reports" / f"{name}.md"
    files = {path.name for path in report.parent.iterdir()}
    assert {f"{name}.json", f"{name}.md"} <= files
    for label in ("splits", "goodness-of-fit", "bland-altman", "curve-parity", "seed-spread", "scans"):
        assert f"{name}--{label}.png" in files, label
    text = report.read_text()
    # the final runs are the members of the deep ensemble: its intervals and its figure are in section 4
    assert f"{name}--interval-calibration-ensemble.png" in files
    assert f"{name}--goodness-of-fit-02.png" in files and f"]({name}--goodness-of-fit-02.png)" in text
    assert "Source of the uncertainty: **measurement + parameter**" in text
    assert "uncertainty.measurement + parameter.pooled.nll" not in text.split("### Per-seed values")[1]
    positions = [text.index(heading) for heading in SECTIONS]
    assert positions == sorted(positions)
    for part in ("train (optimistic)", "valid (optimistic)", "| test |", "### Cost, on the test patients"):
        assert part in text
    assert "### Layer 3: surrogate checks" in text and "### Uncertainty: NLL, CRPS" in text
    assert f"]({name}--splits.png)" in text
    # section 1: the delta to A, the parameters, the frozen numerics
    assert "structural change against A" in text and "frozen numerics" in text
    # section 2: provenance
    assert "dataset hash" in text and f"split seed {small_config.split_seed}" in text
    # section 3: no study
    assert "*less tuned*" in text and "**less tuned**" in text.split("## 1.")[0]
    # section 4: the value of every seed, for every observable and for the scalar quantities
    seeds = text[text.index("### Per-seed values") :]
    assert "| layer | measure | 1000 | 1001 |" in seeds and "| quantity | 1000 | 1001 |" in seeds
    assert seeds.count("| 2 | RMSE against the truth, measured points |") == len(small_config.measured_names)
    # section 5: a verdict on every claim which applies to B
    for claim in (
        "Reproduces the mechanistic system",
        "Accelerates the simulation",
        "Calibrated uncertainty",
    ):
        assert claim in text.split("## 5.")[1]
    document = json.loads(report.with_suffix(".json").read_text())
    assert document["tuning"] == [] and document["summary"]["seeds"] == [1000, 1001]
    assert document["status"]["demonstration"] is True  # two runs, the protocol has five
    assert "**DEMONSTRATION" in text
    assert all(not Path(run).is_absolute() for run in document["runs"])
    assert document["summary"]["observables"]["C"]["nrmse_truth"]["values"]
    with pytest.raises(FileExistsError):
        write_report(runs)


@pytest.mark.usefixtures("two_seeds")
def test_report_with_two_studies(small_config: DataConfig, tiny: LearningConfig, tmp_path: Path) -> None:
    """The launch records of every study in order with their verdicts, the best study in full."""
    path = tmp_path / "study.toml"
    path.write_text(TUNING)
    rejected = run_study(small_config, tiny, read_tuning_config(path), "b_simple_nn")
    write_record(rejected, "reject")
    plot_study(rejected)
    adopted = run_study(small_config, tiny, read_tuning_config(path), "b_simple_nn")
    repeat(adopted, n_seeds=2)
    learning_curve(adopted, shares=(0.5, 1.0), n_seeds=1)
    write_record(adopted, "adopt")
    plot_study(adopted)
    runs = _final_runs(small_config, tiny)

    report = write_report(runs, [rejected, adopted], tmp_path / "out", demonstration="reduced budget")
    text = report.read_text()
    for part in (
        "### Launch record 1:",
        "### Launch record 2:",
        "(reject)",
        "(adopt)",
        "Frozen winning configuration",
        "### The best trial over seeds (the equivalence band)",
        "### Learning curve over the amount of data",
        "### Trials of `tiny`",
        "(best)",
        "### Information criteria, training patients",
    ):
        assert part in text, part
    assert text.index("### Launch record 1:") < text.index("### Launch record 2:")
    assert "**DEMONSTRATION" in text and "reduced budget" in text and "**less tuned**" not in text
    document = json.loads(report.with_suffix(".json").read_text())
    assert [study["verdict"] for study in document["tuning"]] == ["reject", "adopt"]
    assert document["tuning"][1]["best_trial"] in (0, 1) and len(document["tuning"][1]["trials"]) == 2
    assert document["tuning"][1]["repeat"]["select_loss"]["n"] == 2
    assert document["tuning_spent"]["studies"] == 2 and document["tuning_spent"]["trials"] == 4
    assert len(document["tuning_spent"]["final_training_seconds"]) == 2
    assert document["studies"] == [str(path.relative_to(runs_dir())) for path in (rejected, adopted)]
    # the figures of every study lie next to the report and are linked
    stem = report.stem
    for label in ("study1--learning-curves", "study2--grad-norm", "study2--axis-training.learning_rate"):
        assert (report.parent / f"{stem}--{label}.png").is_file(), label
        assert f"]({stem}--{label}.png)" in text, label
    assert (report.parent / f"{stem}--learning-curve-data.png").is_file()
    # the table of a measure reads mean +- std for the three parts of the split
    row = next(
        line
        for line in text.splitlines()
        if line.startswith("| 2 | RMSE against the truth, measured points |")
    )
    assert row.count("+-") == 3


def test_report_of_the_fitted_mechanistic_model(small_data: Path, runs: Path, tmp_path: Path) -> None:
    """A is fitted, not trained: one run without spread, the fit instead of the tuning, the recovery claim."""
    run = _fit_a(small_data, runs)
    report = write_report([run], directory=tmp_path / "out")
    text = report.read_text()
    assert report.name.startswith("absorption--none--a_mechanistic--")
    for heading in SECTIONS:
        assert heading in text
    assert "fitted, not trained" in text and "strategy `sequential`" in text
    assert "### Layer 3: recovery of the generating parameters" in text
    assert "Recovers the mechanistic parameters" in text and "less tuned" not in text
    assert "seeds [0]" in text or "the seeds [" in text
    document = json.loads(report.with_suffix(".json").read_text())
    assert document["status"] == {"demonstration": False, "reasons": [], "less_tuned": False}
    assert document["summary"]["runs"] == 1
    assert document["tuning_spent"]["final_training_seconds"]
    assert not any("Calibrated" == c["claim"] and c["verdict"] == NOT_ASSESSABLE for c in document["claims"])


def test_the_claim_verdicts_follow_the_thresholds_of_the_protocol() -> None:
    protocol = default_protocol()
    limit = protocol.claims.reproduction_nrmse

    def entry(value: float) -> dict:
        return {"mean": value, "std": 0.0, "min": value, "max": value, "values": [value]}

    def summary(nrmse: float, speedup: float, share: float, extrap: float = 0.0) -> dict:
        return {
            "observables": {
                "C": {
                    "nrmse_truth": entry(nrmse),
                    "nrmse_curve": entry(0.05),
                    "nrmse_extrap": entry(extrap),
                }
            },
            "evaluation": {
                "surrogate.speed.speedup": entry(speedup),
                "surrogate.violations.share": entry(share),
                "solver.numerical_error.max_difference": entry(0.001),
                "solver.solver_swap.nrmse_truth.C.delta": entry(-0.001),
            },
        }

    good = {c.claim: c.verdict for c in assess("d_neural_ode", summary(limit / 2, 5.0, 0.0, 0.05), protocol)}
    assert good["Reproduces the mechanistic system"] == SUPPORTED
    assert good["Accelerates the simulation"] == NOT_ASSESSABLE
    assert good["Respects the physical structure"] == SUPPORTED
    assert good["Independent of the solver"] == SUPPORTED
    assert good["Extrapolates beyond the sampling window"] == SUPPORTED
    assert good["Calibrated uncertainty"] == NOT_ASSESSABLE  # the intervals were not scored
    assert good["Fits the partially observed output vector"] == NOT_ASSESSABLE  # the data are fully observed
    bad = {c.claim: c.verdict for c in assess("b_simple_nn", summary(limit * 2, 0.5, 0.3, 1.0), protocol)}
    assert bad["Reproduces the mechanistic system"] == NOT_SUPPORTED
    assert bad["Accelerates the simulation"] == NOT_ASSESSABLE
    assert bad["Respects the physical structure"] == NOT_SUPPORTED
    assert bad["Extrapolates beyond the sampling window"] == NOT_SUPPORTED
    assert "Independent of the solver" not in bad  # B has no solver
    # a projection makes the partial observation a claim
    projected = {
        c.claim: c.verdict for c in assess("b_simple_nn", summary(limit / 2, 5.0, 0.0), protocol, "projected")
    }
    assert projected["Fits the partially observed output vector"] == SUPPORTED
    # only A recovers parameters
    assert "Recovers the mechanistic parameters" in {
        c.claim for c in assess("a_mechanistic", summary(0, 1, 0), protocol)
    }


def test_the_solver_claim_needs_the_tolerances_and_the_swap_and_the_calibration_takes_the_ensemble() -> None:
    protocol = default_protocol()
    limit = protocol.claims.solver_difference

    def entry(value: float) -> dict:
        return {"mean": value, "std": 0.0, "min": value, "max": value, "values": [value]}

    def verdicts(difference: float, delta: float, extra: dict | None = None) -> dict[str, str]:
        summary = {
            "observables": {"C": {}},
            "evaluation": {
                "solver.numerical_error.max_difference": entry(difference),
                "solver.numerical_error.e_num": entry(difference / 2),
                "solver.solver_swap.nrmse_truth.C.delta": entry(delta),
            }
            | (extra or {}),
        }
        return {c.claim: c.verdict for c in assess("d_neural_ode", summary, protocol)}

    assert verdicts(limit / 2, limit / 2)["Independent of the solver"] == SUPPORTED
    # the tolerances alone do not make a model independent of its solver: the swap is a claim of its own
    assert verdicts(limit / 2, -limit * 2)["Independent of the solver"] == NOT_SUPPORTED
    assert verdicts(limit * 2, limit / 2)["Independent of the solver"] == NOT_SUPPORTED
    # the calibration is judged on the interval which holds the parameters, not on the first source by name
    level = protocol.uncertainty.nominal_levels[0]
    measurement = {f"uncertainty.measurement.pooled.coverage.{level:g}": entry(level - 0.5)}
    both = measurement | {f"uncertainty.measurement + parameter.pooled.coverage.{level:g}": entry(level)}
    assert verdicts(0.0, 0.0, measurement)["Calibrated uncertainty"] == NOT_SUPPORTED
    assert verdicts(0.0, 0.0, both)["Calibrated uncertainty"] == SUPPORTED


@pytest.mark.usefixtures("two_seeds")
def test_comparison_of_the_variants_against_a(
    small_config: DataConfig,
    small_data: Path,
    tiny: LearningConfig,
    runs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One row per variant, A as the reference, demonstrations left out, the hybrids prepared and empty."""
    folder = tmp_path / "reports"
    a_run = _fit_a(small_data, runs)
    monkeypatch.setattr(summary_report, "datetime", _clock(1))
    a_report = write_report([a_run], directory=folder)
    monkeypatch.setattr(summary_report, "datetime", _clock(2))
    b_report = write_report(_final_runs(small_config, tiny), directory=folder)
    monkeypatch.setattr(summary_report, "datetime", _clock(3))
    c_report = write_report(
        _final_runs(small_config, tiny, "c_spline"), directory=folder, demonstration="reduced step budget"
    )

    comparison = write_comparison([c_report, b_report, a_report])
    text = comparison.read_text()
    assert comparison.parent == folder and comparison.name.startswith(f"{small_config.name}--comparison--")
    assert "## 1. Purely data-driven surrogates B to E against A" in text
    assert "## 2. Mechanistic-neural hybrids F to I" in text
    # A first, then the surrogates; C is a demonstration and is left out and named
    accuracy = text.split("### Accuracy per observable")[1].split("### Complexity")[0]
    assert accuracy.index("a_mechanistic") < accuracy.index("b_simple_nn") and "c_spline" not in accuracy
    assert "left out as demonstrations**: c_spline (reduced step budget)" in text
    # the values of every seed are one link away, the cost columns are there
    assert f"]({b_report.name}#per-seed-values)" in accuracy
    for column in ("speed-up against A", "spent tuning budget", "training or fit (s)", "parameters k"):
        assert column in text
    assert "less tuned" in text and "reference" in text and "fitted, not tuned" in text
    assert "matched by architecture" in text or "no trained variant" in text
    assert "### Verdicts on the claims" in text and "Recovers the mechanistic parameters" in text
    assert "No hybrid variant is implemented yet" in text
    for variant in ("f_algebraic", "g_ude", "h_pinn", "i_coupled"):
        assert f"| {variant} |" in text

    # the same trunk is the precondition, and a demonstration alone is no comparison
    with pytest.raises(ValueError, match="demonstration"):
        write_comparison([c_report])
    with pytest.raises(ValueError, match="no report"):
        write_comparison([])
    other = json.loads(b_report.with_suffix(".json").read_text()) | {
        "variant": "e_latent_ode",
        "split_seed": 99,
    }
    elsewhere = folder / "e.md"
    elsewhere.write_text("")
    elsewhere.with_suffix(".json").write_text(json.dumps(other))
    with pytest.raises(ValueError, match="split_seed"):
        write_comparison([b_report, elsewhere])
    with pytest.raises(ValueError, match="two reports"):
        write_comparison([b_report, b_report])


@pytest.mark.usefixtures("two_seeds")
def test_reports_and_comparison_on_lotka_volterra_with_variant_a(
    lotka_config: DataConfig, tiny: LearningConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Single-Variant Reports of A and B and their comparison on the second small case."""
    folder = tmp_path / "reports"
    a_run = fit_run(lotka_config, n_starts=2, max_iterations=20)
    evaluate(a_run)
    monkeypatch.setattr(summary_report, "datetime", _clock(1))
    a_report = write_report([a_run], directory=folder)
    monkeypatch.setattr(summary_report, "datetime", _clock(2))
    b_report = write_report(_final_runs(lotka_config, tiny), directory=folder)
    a_text, b_text = a_report.read_text(), b_report.read_text()
    assert (
        "Recovers the mechanistic parameters" in a_text
        and "Recovers the mechanistic parameters" not in b_text
    )
    assert "Source of the uncertainty: **measurement + parameter**" in a_text
    assert "Source of the uncertainty: **measurement + parameter**" in b_text
    comparison = write_comparison([b_report, a_report])
    assert comparison.name.startswith(f"{lotka_config.name}--comparison--")
    accuracy = comparison.read_text().split("### Accuracy per observable")[1].split("### Complexity")[0]
    assert accuracy.index("a_mechanistic") < accuracy.index("b_simple_nn")
