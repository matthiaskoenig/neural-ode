"""The fits of a published model in stages, and the check against the prediction of its authors."""

import dataclasses

import numpy as np
import pytest
from sbml2jax.model import SolverSettings

from hybridode.data.config import FitParameter, read_data_config
from hybridode.data.dataset import Panel
from hybridode.data.fitdata import from_panel
from hybridode.data.simulate import panel_model
from hybridode.data.studies import StudiesConfig, load_studies
from hybridode.mechanistic.predict import Predictor
from hybridode.mechanistic.stages import ALL_STAGE, read_published_fit, reproduction, stages_of_studies

from .conftest import CONFIGS
from .test_studies import made_up  # noqa: F401  (the fixture of the made-up studies)


def _parameters(*stages: str) -> dict[str, FitParameter]:
    return {f"p{k}": FitParameter(lower=0.1, upper=10, stage=stage) for k, stage in enumerate(stages)}


def test_a_stage_is_the_data_of_one_fit_and_its_parameters(made_up: StudiesConfig) -> None:  # noqa: F811
    studies = load_studies(made_up)
    stages, skipped = stages_of_studies(studies, _parameters("PK", "PK", "PD"))
    # the made-up measurements are all of the fit PK, so PD has no curve and is left out
    assert [s.name for s in stages] == ["PK"] and skipped == ["PD"]
    assert list(stages[0].parameters) == ["p0", "p1"]
    assert len(stages[0].data) == 4  # the repeated group is left out


def test_parameters_without_a_stage_are_fitted_at_once_to_all_the_data(made_up: StudiesConfig) -> None:  # noqa: F811
    stages, skipped = stages_of_studies(load_studies(made_up), _parameters("", ""))
    assert [s.name for s in stages] == [ALL_STAGE] and not skipped
    assert list(stages[0].parameters) == ["p0", "p1"]


def test_some_stages_and_some_none_is_an_error(made_up: StudiesConfig) -> None:  # noqa: F811
    with pytest.raises(ValueError, match="every fitted parameter"):
        stages_of_studies(load_studies(made_up), _parameters("PK", ""))


def test_the_apixaban_parameters_are_two_stages() -> None:
    parameters = read_data_config(CONFIGS / "data" / "apixaban.toml").fit_parameters
    stages = {p.stage for p in parameters.values()}
    assert stages == {"PK", "PD"}
    assert sum(p.stage == "PK" for p in parameters.values()) == 14
    assert sum(p.stage == "PD" for p in parameters.values()) == 10


def test_reproduction_is_zero_for_the_model_which_made_the_prediction(
    small_panel: Panel, small_config
) -> None:
    data = from_panel(small_panel, small_config, kinds={"train": "training", "valid": "validation"})
    model = panel_model(small_config)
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
