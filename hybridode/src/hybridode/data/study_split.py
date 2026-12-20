"""The split of the study data into `train`, `valid` and `test`, by study and stratified by condition.

The unit of the study data is a mapping, one observable of one group of one study. A split by mapping
leaves the same study, dose and population in the training and in the test part, and the test error then
measures little more than the noise. The split is therefore **by study**: a study is in exactly one part.

The studies are not alike: a few carry the special conditions (a population, a drug given together with the
model drug, a route), most are healthy volunteers with a single dose. A random split can put the only study
of a condition into the test part. The studies are therefore **stratified**: each gets the stratum of its
rarest condition (a value of one of the columns named by `stratify_by`, shared by the fewest studies), the
parts are filled from each stratum in proportion, and a stratum keeps at least one study in `train`, which a
stratum of one study makes the only one. The counts of every part are reported, so a condition which the
test part does not cover is visible.

This is not the split of the published fit, which selects single mappings inside a study by scientific
question and has no test part; that one stays in the `kind` column which the loader reads, and the fit of
the published model keeps it.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from hybridode.data.config import ConfigError
from hybridode.data.studies import StudyData

#: the kind of the curves of each part of the split
KIND_OF = {"train": "training", "valid": "validation", "test": "test"}
#: the kind which stays whatever the part of its study: a curve which is excluded and shown
OUTLIER = "outlier"


@dataclass(frozen=True)
class StudySplit:
    """The part and the stratum of every study.

    Attributes:
        part: `train`, `valid` or `test` of each study, by name.
        stratum: The rarest condition of each study (`column=value`).
    """

    part: dict[str, str]
    stratum: dict[str, str]

    def apply(self, studies: StudyData) -> StudyData:
        """The studies with the `kind` of every measurement set by the part of its study.

        An `outlier` stays an outlier. A study which is not in the split (only outliers) keeps its kind.
        """
        kind = np.asarray(
            [
                row if row == OUTLIER or study not in self.part else KIND_OF[self.part[study]]
                for study, row in zip(studies.columns["study"], studies.columns["kind"], strict=True)
            ],
            dtype=object,
        )
        return StudyData({**studies.columns, "kind": kind}, studies.groups)

    def counts(self, studies: StudyData) -> list[dict[str, object]]:
        """The number of studies, series and points in each part, and the studies of each stratum."""
        study, series = studies.columns["study"], studies.columns["series"]
        rows = []
        for part in KIND_OF:
            names = sorted(name for name, p in self.part.items() if p == part)
            in_part = np.isin(study, names)
            strata = Counter(self.stratum[name] for name in names)
            rows.append(
                {
                    "part": part,
                    "studies": len(names),
                    "series": len(set(zip(study[in_part], series[in_part], strict=True))),
                    "points": int(in_part.sum()),
                    "strata": ", ".join(f"{key} ({n})" for key, n in sorted(strata.items())),
                }
            )
        return rows


def _strata(studies: StudyData, names: list[str], stratify_by: tuple[str, ...]) -> dict[str, str]:
    """The rarest condition of every study, `column=value`; without columns every study has the same."""
    if not stratify_by:
        return dict.fromkeys(names, "all")
    for column in stratify_by:
        if column not in studies.columns:
            raise ConfigError(f"stratify_by names the column {column!r}, which the studies do not have")
    study = studies.columns["study"]
    tokens = {
        name: {
            f"{column}={value}"
            for column in stratify_by
            for value in set(studies.columns[column][study == name])
        }
        for name in names
    }
    frequency = Counter(token for held in tokens.values() for token in held)
    return {name: min(held, key=lambda token: (frequency[token], token)) for name, held in tokens.items()}


def _take(
    members: dict[str, list[str]], taken: dict[str, int], fraction: float, total: int
) -> dict[str, int]:
    """How many studies of each stratum go to one part: in proportion, and one stays in `train`."""
    give, remainder = {}, {}
    for key, studies in members.items():
        ideal = fraction * len(studies)
        room = len(studies) - taken[key] - 1
        give[key] = max(0, min(int(np.floor(ideal)), room))
        remainder[key] = ideal - np.floor(ideal)
    missing = total - sum(give.values())
    order = sorted(members, key=lambda key: (-remainder[key], -len(members[key]), key))
    while missing > 0:
        open_ = [key for key in order if len(members[key]) - taken[key] - give[key] - 1 > 0]
        if not open_:
            break
        give[open_[0]] += 1
        # the next study goes to the stratum whose share is furthest from its quota
        remainder[open_[0]] -= 1
        order = sorted(members, key=lambda key: (-remainder[key], -len(members[key]), key))
        missing -= 1
    return give


def split_studies(
    studies: StudyData,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
    stratify_by: tuple[str, ...] = (),
) -> StudySplit:
    """Splits the studies into `train`, `valid` and `test`, each study into one part.

    Args:
        studies: The measurements; a study which only has outliers is left out of the split.
        validation_fraction: Share of the studies which decide the setting of the model.
        test_fraction: Share of the studies which only the final evaluation uses.
        seed: Seed of the order of the studies within a stratum; the same seed gives the same split.
        stratify_by: Columns whose values are the conditions; empty is a random split by study.

    Returns:
        The part and the stratum of every study.

    Raises:
        ConfigError: There are fewer than three studies, a column is unknown, or the strata leave a part
            without a study.
    """
    kind, study = studies.columns["kind"], studies.columns["study"]
    names = sorted({str(name) for name in study[kind != OUTLIER]})
    if len(names) < 3:
        raise ConfigError(f"a split into three parts needs at least three studies, there are {len(names)}")
    stratum = _strata(studies, names, stratify_by)
    rng = np.random.default_rng(seed)
    members = {key: [n for n in names if stratum[n] == key] for key in sorted(set(stratum.values()))}
    for listed in members.values():
        rng.shuffle(listed)
    part = dict.fromkeys(names, "train")
    taken = dict.fromkeys(members, 0)
    for name, fraction in (("test", test_fraction), ("valid", validation_fraction)):
        # at least one study unless the fraction is zero; halves round up, not to the even number
        total = max(1, int(np.floor(fraction * len(names) + 0.5))) if fraction > 0 else 0
        give = _take(members, taken, fraction, total)
        for key, listed in members.items():
            for chosen in listed[taken[key] : taken[key] + give[key]]:
                part[chosen] = name
            taken[key] += give[key]
        if total and not any(p == name for p in part.values()):
            raise ConfigError(f"the strata leave the {name} part without a study")
    return StudySplit(part, stratum)
