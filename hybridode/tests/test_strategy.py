"""The stages of a fit, the fit strategies and the model validation which decides on them."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from sbml2jax.model import SolverSettings

from hybridode.data.config import ConfigError, DataConfig, FitParameter, read_data_config
from hybridode.data.dataset import SyntheticData
from hybridode.data.fitdata import from_synthetic
from hybridode.data.simulate import mechanistic_model
from hybridode.data.studies import StudiesConfig, load_studies
from hybridode.evaluation.fit_metrics import fit_tables
from hybridode.setup.variants.a_mechanistic import Predictor
from hybridode.tuning.fitting.stages import (
    ALL_STAGE,
    read_published_fit,
    reproduction,
    stages_of_studies,
    stages_of_synthetic,
)
from hybridode.tuning.fitting.strategy import (
    Validation,
    choose,
    final_model,
    fit_stages,
    validate,
    write_validation,
)

from .conftest import CONFIGS, write_data

KINDS = {"train": "training", "valid": "validation"}


def _fits(config: DataConfig) -> dict[str, str]:
    return {name: observable.fit for name, observable in config.observables.items()}


@pytest.fixture(scope="module")
def data(small_synthetic: SyntheticData, small_config: DataConfig):
    return from_synthetic(small_synthetic, small_config, kinds=KINDS)


def test_the_strategy_is_sequential_unless_the_data_file_says_global(tmp_path: Path) -> None:
    assert read_data_config(CONFIGS / "apixaban.toml").fit_strategy == "sequential"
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
    # `Agut` is measured but has no stage: no parameter is fitted to it
    assert _fits(small_config) == {"Agut": "", "C": "PK", "E": "PD", "Aelim": "PK"}
    assert {name: p.stage for name, p in small_config.fit_parameters.items()} == {
        "ka": "PK",
        "CL": "PK",
        "Vplasma": "PK",
        "Emax": "PD",
        "EC50": "PD",
    }


def test_sequential_stages_of_a_synthetic_fit_the_curves_of_their_observables(
    data, small_config: DataConfig
) -> None:
    stages, skipped = stages_of_synthetic(data, small_config.fit_parameters, _fits(small_config))
    assert [s.name for s in stages] == ["PK", "PD"] and not skipped
    pk, pd = stages
    assert list(pk.parameters) == ["ka", "CL", "Vplasma"] and list(pd.parameters) == ["Emax", "EC50"]
    assert set(pk.data.observables[k] for k in set(pk.data.point_observable)) == {"C", "Aelim"}
    assert set(pd.data.observables[k] for k in set(pd.data.point_observable)) == {"E"}
    # the points of an observable without a stage belong to no stage
    unstaged = int((np.asarray(data.point_observable) == data.observables.index("Agut")).sum())
    assert unstaged > 0 and len(pk.data) + len(pd.data) == len(data) - unstaged


def test_the_global_strategy_is_one_stage_with_everything(data, small_config: DataConfig) -> None:
    stages, skipped = stages_of_synthetic(data, small_config.fit_parameters, _fits(small_config), "global")
    assert [s.name for s in stages] == [ALL_STAGE] and not skipped
    assert set(stages[0].parameters) == {"ka", "CL", "Vplasma", "Emax", "EC50"}
    assert len(stages[0].data) == len(data)


def test_a_fit_which_no_parameter_names_or_an_unknown_strategy_is_an_error(
    data, small_config: DataConfig
) -> None:
    with pytest.raises(ValueError, match="no parameter names"):
        stages_of_synthetic(data, small_config.fit_parameters, {"C": "PK", "E": "ADME", "Aelim": "PK"})
    with pytest.raises(ValueError, match="strategy is one of"):
        stages_of_synthetic(data, small_config.fit_parameters, _fits(small_config), "parallel")
    with pytest.raises(ValueError, match="every fitted parameter"):
        stages_of_synthetic(data, {"a": FitParameter(0.1, 1, stage="PK"), "b": FitParameter(0.1, 1)}, {})


def test_the_global_strategy_ignores_the_stage_of_studies(made_up: StudiesConfig) -> None:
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
    model = mechanistic_model(small_config)
    settings = SolverSettings(rtol=small_config.rtol, atol=small_config.atol)
    out = {}
    for strategy in ("sequential", "global"):
        stages, _ = stages_of_synthetic(data, small_config.fit_parameters, _fits(small_config), strategy)
        out[strategy] = fit_stages(model, stages, settings, n_starts=2, max_iterations=40)
    return out


def test_a_later_stage_is_fitted_with_the_estimates_of_the_earlier_one(both) -> None:
    first, second = both["sequential"]
    assert first.stage.name == "PK" and second.stage.name == "PD"
    volume = float(second.model.p[second.model.module.INPUTS.index("Vplasma")])
    assert volume == pytest.approx(float(first.best[first.objective.names.index("Vplasma")]), rel=1e-12)
    assert len(both["global"]) == 1 and both["global"][0].objective.names == (
        "ka",
        "CL",
        "Vplasma",
        "Emax",
        "EC50",
    )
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


def _parameters(*stages: str) -> dict[str, FitParameter]:
    return {f"p{k}": FitParameter(lower=0.1, upper=10, stage=stage) for k, stage in enumerate(stages)}


def test_a_stage_is_the_data_of_one_fit_and_its_parameters(made_up: StudiesConfig) -> None:
    studies = load_studies(made_up)
    stages, skipped = stages_of_studies(studies, _parameters("PK", "PK", "PD"))
    # the made-up measurements are all of the fit PK, so PD has no curve and is left out
    assert [s.name for s in stages] == ["PK"] and skipped == ["PD"]
    assert list(stages[0].parameters) == ["p0", "p1"]
    assert len(stages[0].data) == 4  # the repeated group is left out


def test_parameters_without_a_stage_are_fitted_at_once_to_all_the_data(made_up: StudiesConfig) -> None:
    stages, skipped = stages_of_studies(load_studies(made_up), _parameters("", ""))
    assert [s.name for s in stages] == [ALL_STAGE] and not skipped
    assert list(stages[0].parameters) == ["p0", "p1"]


def test_some_stages_and_some_none_is_an_error(made_up: StudiesConfig) -> None:
    with pytest.raises(ValueError, match="every fitted parameter"):
        stages_of_studies(load_studies(made_up), _parameters("PK", ""))


def test_the_apixaban_parameters_are_two_stages() -> None:
    parameters = read_data_config(CONFIGS / "apixaban.toml").fit_parameters
    stages = {p.stage for p in parameters.values()}
    assert stages == {"PK", "PD"}
    assert sum(p.stage == "PK" for p in parameters.values()) == 14
    assert sum(p.stage == "PD" for p in parameters.values()) == 10


def test_reproduction_is_zero_for_the_model_which_made_the_prediction(
    small_synthetic: SyntheticData, small_config
) -> None:
    data = from_synthetic(small_synthetic, small_config, kinds={"train": "training", "valid": "validation"})
    model = mechanistic_model(small_config)
    settings = SolverSettings(rtol=small_config.rtol, atol=small_config.atol)
    ours = np.asarray(Predictor(model, data, settings)())
    same = reproduction(model, dataclasses.replace(data, published=ours), settings)
    assert same["n"] == len(data) and same["max"] == 0.0
    assert same["cost"] == pytest.approx(same["cost_published"])
    # a published prediction which is ten percent higher shows as that difference
    off = reproduction(model, dataclasses.replace(data, published=1.1 * ours), settings)
    assert off["median"] == pytest.approx(0.1 / 1.1, rel=1e-6) and off["max"] < 0.1
    # points without a published prediction are not compared
    half = data.published.copy()
    half[::2] = ours[::2]
    assert (
        reproduction(model, dataclasses.replace(data, published=half), settings)["n"] == (len(data) + 1) // 2
    )


def test_the_best_start_of_a_published_fit_is_read(tmp_path) -> None:
    table = tmp_path / "optimization_result.tsv"
    table.write_text(
        "run\tsuccess\tduration\tcost\tk\tf\tmessage\tx0.k\tx0.f\n"
        "0\tTrue\t5\t12.5\t0.3\t2\tdone\t1\t1\n"
        "1\tTrue\t5\t10.0\t0.4\t3\tdone\t1\t1\n",
        encoding="utf-8",
    )
    estimates, cost = read_published_fit(table)
    assert estimates == {"k": 0.4, "f": 3.0} and cost == 10.0
