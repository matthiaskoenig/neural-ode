"""The split of the study data by study, stratified by condition."""

from collections import Counter

import numpy as np
import pytest

from hybridode.data.config import ConfigError
from hybridode.data.fitdata import from_studies
from hybridode.data.studies import Group, StudyData
from hybridode.data.study_split import KIND_OF, split_studies

#: the conditions of the made-up studies and how many studies hold each: common, a few, one only
CONDITIONS = {"healthy": 12, "renal": 4, "elderly": 3, "microdose": 1}


def _studies() -> StudyData:
    """Twenty studies of two series each, a condition per study, with an outlier in the first of each."""
    columns: dict[str, list] = {key: [] for key in ("study", "series", "group", "fit", "observable", "kind")}
    columns |= {key: [] for key in ("time", "value", "prediction", "sd", "n", "health")}
    groups = {}
    number = 0
    for condition, count in CONDITIONS.items():
        for _ in range(count):
            study = f"S{number:02d}"
            groups[(study, "g")] = Group(study, "g", 0.0, 100.0, {}, (), 0.0)
            for series in ("a", "b"):
                kind = "outlier" if (series, number % 5) == ("b", 0) else "training"
                for time in (10.0, 20.0):
                    for key, value in {
                        "study": study, "series": series, "group": "g", "fit": "PK", "observable": "C",
                        "kind": kind, "time": time, "value": 1.0, "prediction": 1.0, "sd": 0.1, "n": 5.0,
                        "health": condition,
                    }.items():  # fmt: skip
                        columns[key].append(value)
            number += 1
    return StudyData({key: np.asarray(values) for key, values in columns.items()}, groups)


@pytest.fixture(scope="module")
def studies() -> StudyData:
    return _studies()


def test_every_study_is_in_one_part_and_each_part_has_studies(studies: StudyData) -> None:
    split = split_studies(studies, 0.2, 0.2, seed=0, stratify_by=("health",))
    assert set(split.part) == {f"S{n:02d}" for n in range(20)} and set(split.part.values()) == set(KIND_OF)
    parts = Counter(split.part.values())
    assert parts == {"train": 12, "valid": 4, "test": 4}
    # the measurements of a study are of the kind of its part, whatever the series
    kinds = split.apply(studies)
    for study, part in split.part.items():
        assert set(kinds.columns["kind"][kinds.columns["study"] == study]) <= {KIND_OF[part], "outlier"}


def test_the_split_is_the_same_for_the_same_seed_and_differs_for_another(studies: StudyData) -> None:
    first = split_studies(studies, 0.2, 0.2, 3, ("health",))
    assert split_studies(studies, 0.2, 0.2, 3, ("health",)).part == first.part
    assert split_studies(studies, 0.2, 0.2, 4, ("health",)).part != first.part


def test_the_strata_are_covered_and_the_only_study_of_a_condition_trains(studies: StudyData) -> None:
    split = split_studies(studies, 0.2, 0.2, 0, ("health",))
    by_condition: dict[str, Counter] = {}
    for study, part in split.part.items():
        by_condition.setdefault(split.stratum[study], Counter())[part] += 1
    # the one microdose study stays in the training part: a condition of one study cannot be in two parts
    assert by_condition["health=microdose"] == {"train": 1}
    # a condition of several studies is in the training part and in the others in proportion
    assert by_condition["health=healthy"] == {"train": 8, "valid": 2, "test": 2}
    assert by_condition["health=renal"]["train"] >= 1 and sum(by_condition["health=renal"].values()) == 4
    assert all(counter["train"] >= 1 for counter in by_condition.values())


def test_the_counts_say_what_every_part_holds(studies: StudyData) -> None:
    split = split_studies(studies, 0.2, 0.2, 0, ("health",))
    rows = {row["part"]: row for row in split.counts(studies)}
    assert [rows[p]["studies"] for p in ("train", "valid", "test")] == [12, 4, 4]
    assert sum(row["points"] for row in rows.values()) == len(studies)
    assert "health=healthy" in rows["test"]["strata"]


def test_the_parts_become_the_kinds_of_the_fit_data(studies: StudyData) -> None:
    kinds = split_studies(studies, 0.2, 0.2, 0, ("health",)).apply(studies)
    data = from_studies(kinds)
    assert set(data.kinds) == {"training", "validation", "test", "outlier"}
    # outliers stay outliers: the excluded curves are shown, whatever the part
    assert set(kinds.columns["kind"][studies.columns["kind"] == "outlier"]) == {"outlier"}


def test_without_a_column_the_split_is_random_by_study_and_a_wrong_one_is_an_error(
    studies: StudyData,
) -> None:
    split = split_studies(studies, 0.2, 0.2, 0)
    assert set(split.stratum.values()) == {"all"} and Counter(split.part.values()) == {
        "train": 12,
        "valid": 4,
        "test": 4,
    }
    with pytest.raises(ConfigError, match="column 'colour'"):
        split_studies(studies, 0.2, 0.2, 0, ("colour",))
    with pytest.raises(ConfigError, match="at least three studies"):
        split_studies(studies.select(study=("S00", "S01")), 0.2, 0.2, 0)


def test_the_conditions_of_the_apixaban_studies_are_named_in_its_configuration() -> None:
    from hybridode.data.studies import read_studies_config

    from .conftest import CONFIGS

    config = read_studies_config(CONFIGS / "studies" / "apixaban.toml")
    assert {"health", "coadministration", "dosing", "route"} <= set(config.stratify_by)
    # the tissue says what was measured and is no condition of a group
    assert "tissue" not in config.stratify_by


def test_a_study_takes_the_stratum_of_its_rarest_condition(studies: StudyData) -> None:
    """With two columns a study has two conditions; the one which fewer studies share names its stratum."""
    route = np.where(studies.columns["study"] == "S00", "iv", "oral")
    both = StudyData({**studies.columns, "route": route}, studies.groups)
    split = split_studies(both, 0.2, 0.2, 0, ("health", "route"))
    # S00 is healthy (12 studies) and iv (one study): its stratum is the route
    assert split.stratum["S00"] == "route=iv" and split.part["S00"] == "train"
    assert split.stratum["S19"] == "health=microdose"
    # the other healthy studies are in the stratum of their health, as before
    assert {split.stratum[f"S{n:02d}"] for n in range(1, 12)} == {"health=healthy"}


def test_a_part_with_a_fraction_of_zero_gets_no_study(studies: StudyData) -> None:
    split = split_studies(studies, 0.0, 0.25, 0, ("health",))
    assert Counter(split.part.values()) == {"train": 15, "test": 5}
    assert not split_studies(studies, 0.0, 0.0, 0, ("health",)).part.keys() - set(split.part)
    assert set(split_studies(studies, 0.0, 0.0, 0, ("health",)).part.values()) == {"train"}
