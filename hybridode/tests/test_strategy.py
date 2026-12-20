"""The fit strategies (sequential or global) and the model validation which decides on them."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from sbml2jax.model import SolverSettings

from hybridode.data.config import ConfigError, DataConfig, FitParameter, read_data_config
from hybridode.data.dataset import Panel
from hybridode.data.fitdata import from_panel
from hybridode.data.simulate import panel_model
from hybridode.data.studies import StudiesConfig, load_studies
from hybridode.mechanistic.predict import Predictor
from hybridode.mechanistic.report import write_fit_report
from hybridode.mechanistic.stages import ALL_STAGE, stages_of_panel, stages_of_studies
from hybridode.mechanistic.strategy import (
    Validation,
    choose,
    final_model,
    fit_stages,
    validate,
    write_validation,
)
from hybridode.shared.fit_metrics import fit_tables

from .conftest import CONFIGS, write_data
from .test_studies import made_up  # noqa: F401  (the fixture of the made-up studies)

KINDS = {"train": "training", "valid": "validation"}


def _fits(config: DataConfig) -> dict[str, str]:
    return {name: observable.fit for name, observable in config.observables.items()}


@pytest.fixture(scope="module")
def data(small_panel: Panel, small_config: DataConfig):
    return from_panel(small_panel, small_config, kinds=KINDS)


def test_the_strategy_is_sequential_unless_the_data_file_says_global(tmp_path: Path) -> None:
    assert read_data_config(CONFIGS / "data" / "apixaban.toml").fit_strategy == "sequential"
    base = write_data(tmp_path)
    assert read_data_config(base).fit_strategy == "sequential"
    text = base.read_text()
    chosen = tmp_path / "global.toml"
    chosen.write_text(text.replace('[fit]\nstrategy = "sequential"', '[fit]\nstrategy = "global"'))
    assert read_data_config(chosen).fit_strategy == "global"
    # the strategy and the stage of an observable are no part of the data
    assert read_data_config(chosen).data_hash() == read_data_config(base).data_hash()
    bare = tmp_path / "bare.toml"
    bare.write_text("\n".join(line for line in text.splitlines() if not line.startswith("fit = ")) + "\n")
    assert (
        bare.read_text() != text and read_data_config(bare).data_hash() == read_data_config(base).data_hash()
    )
    assert {o.fit for o in read_data_config(bare).observables.values()} == {""}
    chosen.write_text(text.replace('strategy = "sequential"', 'strategy = "parallel"'))
    with pytest.raises(ConfigError, match="strategy must be one of"):
        read_data_config(chosen)


def test_the_observables_of_absorption_name_the_fit_which_uses_them(small_config: DataConfig) -> None:
    assert _fits(small_config) == {"C": "PK", "E": "PD", "Aelim": "PK"}
    assert {name: p.stage for name, p in small_config.fit_parameters.items()} == {
        "Vplasma": "PK",
        "Emax": "PD",
        "EC50": "PD",
    }


def test_sequential_stages_of_a_panel_fit_the_curves_of_their_observables(
    data, small_config: DataConfig
) -> None:
    stages, skipped = stages_of_panel(data, small_config.fit_parameters, _fits(small_config))
    assert [s.name for s in stages] == ["PK", "PD"] and not skipped
    pk, pd = stages
    assert list(pk.parameters) == ["Vplasma"] and list(pd.parameters) == ["Emax", "EC50"]
    assert set(pk.data.observables[k] for k in set(pk.data.point_observable)) == {"C", "Aelim"}
    assert set(pd.data.observables[k] for k in set(pd.data.point_observable)) == {"E"}
    assert len(pk.data) + len(pd.data) == len(data)


def test_the_global_strategy_is_one_stage_with_everything(data, small_config: DataConfig) -> None:
    stages, skipped = stages_of_panel(data, small_config.fit_parameters, _fits(small_config), "global")
    assert [s.name for s in stages] == [ALL_STAGE] and not skipped
    assert set(stages[0].parameters) == {"Vplasma", "Emax", "EC50"} and len(stages[0].data) == len(data)


def test_a_fit_which_no_parameter_names_or_an_unknown_strategy_is_an_error(
    data, small_config: DataConfig
) -> None:
    with pytest.raises(ValueError, match="no parameter names"):
        stages_of_panel(data, small_config.fit_parameters, {"C": "PK", "E": "ADME", "Aelim": "PK"})
    with pytest.raises(ValueError, match="strategy is one of"):
        stages_of_panel(data, small_config.fit_parameters, _fits(small_config), "parallel")
    with pytest.raises(ValueError, match="every fitted parameter"):
        stages_of_panel(data, {"a": FitParameter(0.1, 1, stage="PK"), "b": FitParameter(0.1, 1)}, {})


def test_the_global_strategy_ignores_the_stage_of_studies(made_up: StudiesConfig) -> None:  # noqa: F811
    parameters = {
        f"p{k}": FitParameter(lower=0.1, upper=10, stage=s) for k, s in enumerate(("PK", "PK", "PD"))
    }
    stages, skipped = stages_of_studies(load_studies(made_up), parameters, strategy="global")
    assert [s.name for s in stages] == [ALL_STAGE] and not skipped
    assert list(stages[0].parameters) == ["p0", "p1", "p2"]
    # sequential, the same parameters are two stages, and PD has no curve here
    stages, skipped = stages_of_studies(load_studies(made_up), parameters)
    assert [s.name for s in stages] == ["PK"] and skipped == ["PD"]


@pytest.fixture(scope="module")
def both(data, small_config: DataConfig):
    """Both strategies fitted on absorption with a small budget."""
    model = panel_model(small_config)
    settings = SolverSettings(rtol=small_config.rtol, atol=small_config.atol)
    out = {}
    for strategy in ("sequential", "global"):
        stages, _ = stages_of_panel(data, small_config.fit_parameters, _fits(small_config), strategy)
        out[strategy] = fit_stages(model, stages, settings, n_starts=2, max_iterations=40)
    return out


def test_a_later_stage_is_fitted_with_the_estimates_of_the_earlier_one(both) -> None:
    first, second = both["sequential"]
    assert first.stage.name == "PK" and second.stage.name == "PD"
    volume = float(second.model.p[second.model.module.INPUTS.index("Vplasma")])
    assert volume == pytest.approx(float(first.best[first.objective.names.index("Vplasma")]), rel=1e-12)
    assert len(both["global"]) == 1 and both["global"][0].objective.names == ("Vplasma", "Emax", "EC50")
    for fits in both.values():
        for f in fits:
            assert f.prediction.shape == (len(f.stage.data),) and np.isfinite(f.result.best.cost)


def test_validation_compares_the_error_on_the_validation_curves_with_the_training_error(
    both, data, small_config: DataConfig
) -> None:
    settings = SolverSettings(rtol=small_config.rtol, atol=small_config.atol)
    for strategy, fits in both.items():
        model = final_model(fits)
        decision = validate(model, data, settings, strategy)
        assert decision.n_validation > 0 and np.isfinite([decision.training, decision.validation]).all()
        assert decision.ratio == pytest.approx(decision.validation / decision.training)
        assert decision.accepted == (decision.ratio <= decision.max_ratio)
        # the numbers are the `RMSE_w` of the kinds in the tables of the measures, on the same points
        kinds = {
            row["kind"]: row for row in fit_tables(data, np.asarray(Predictor(model, data, settings)())).kinds
        }
        assert decision.training == pytest.approx(kinds["training"]["RMSE_w"], rel=1e-9)
        assert decision.validation == pytest.approx(kinds["validation"]["RMSE_w"], rel=1e-9)
        assert decision.n_validation == kinds["validation"]["n"]
    # the final model of the sequential fit holds the estimates of both stages
    names = [n for f in both["sequential"] for n in f.objective.names]
    model = final_model(both["sequential"])
    for n, value in zip(names, np.concatenate([f.best for f in both["sequential"]]), strict=True):
        assert float(model.p[model.module.INPUTS.index(n)]) == pytest.approx(value, rel=1e-9)
    # a limit nothing can meet refuses the fit
    assert not validate(final_model(both["global"]), data, settings, "global", max_ratio=1e-9).accepted


def test_the_strategy_with_the_lowest_validation_error_holds() -> None:
    def made(strategy: str, validation: float, accepted: bool) -> Validation:
        return Validation(strategy, 1.0, validation, 10, validation, 2.0, accepted)

    assert choose([made("sequential", 1.5, True), made("global", 1.2, True)]).strategy == "global"
    # an accepted fit wins against a better one which is not
    assert choose([made("sequential", 1.5, True), made("global", 0.5, False)]).strategy == "sequential"
    # none accepted: the best of them is named and not accepted
    best = choose([made("sequential", 3.0, False), made("global", 2.5, False)])
    assert best.strategy == "global" and not best.accepted
    assert dataclasses.is_dataclass(best)


def test_the_decision_is_recorded(tmp_path: Path) -> None:
    decisions = [
        Validation("sequential", 1.0, 1.4, 10, 1.4, 2.0, True),
        Validation("global", 1.0, 3.0, 10, 3.0, 2.0, False),
    ]
    write_validation(tmp_path / "validation.json", decisions, choose(decisions))
    record = json.loads((tmp_path / "validation.json").read_text())
    assert record["holds"] == "sequential" and record["accepted"] is True
    assert [d["strategy"] for d in record["decisions"]] == ["sequential", "global"]
    assert record["decisions"][1]["ratio"] == 3.0 and record["decisions"][1]["accepted"] is False


def test_the_report_of_a_fit_holds_the_estimates_the_decision_and_the_test_measures(
    both, data, small_config: DataConfig, tmp_path: Path
) -> None:
    settings = SolverSettings(rtol=small_config.rtol, atol=small_config.atol)
    fits = both["sequential"]
    decision = validate(final_model(fits), data, settings, "sequential")
    test = fit_tables(data, np.asarray(Predictor(final_model(fits), data, settings)()))
    budget = {"starts": 2, "iterations": 40, "ratio": 2.0}
    text = write_fit_report(
        tmp_path / "report.md", "absorption", "simulated", budget, fits, [decision], decision, test
    ).read_text()
    assert "strategy which holds: `sequential`" in text
    for stage_fit in fits:
        for name in stage_fit.objective.names:
            assert f"| {stage_fit.stage.name} | {name} |" in text
    assert f"| sequential | {decision.training:.4g}" in text
    assert "| training |" in text and "| validation |" in text
    without = write_fit_report(
        tmp_path / "none.md", "absorption", "simulated", budget, fits, [decision], decision, None
    ).read_text()
    assert "Not evaluated" in without
