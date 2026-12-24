"""The data of a parameter fit and of the evaluation of its result, from simulated or from real data.

The mechanistic model is judged against measurements, and where they come from is a switch: the
synthetic data of simulated patients (`from_synthetic`, the truth is known) or the measurements of published
studies (`from_studies`, the truth is not). Everything which follows, the prediction, the fit and
the measures, reads only this structure, so it is the same code for both.

A **point** is one measurement. A **curve** is the points of one observable in one simulation: the
unit of the weight of the objective and of the normalization of a residual. A **mapping** is a
group of curves which are reported together, one series of a study or the curves of one group of
trajectories and observable; its **label** is the study or the group, the colour of a figure. A **kind** is
the role of a curve in the fit: `training` curves enter the objective, `validation` curves are only
evaluated; without a fit, every curve is of kind `all`. A **run** is one simulation, with the
conditions which are set in the model before it starts.

**Residual and weight.** The residual of a point is normalized by the mean of the data of its curve,
`r = (y - f) / mean(y of the curve)`, which makes curves of different quantities comparable. The weight
of a point is `w = (n_k / N_k) * |y| / sd`: the weight `n_k` of its curve (the number of subjects)
divided by the number `N_k` of points of the curve, times the inverse coefficient of variation of the
point. A missing standard deviation of a curve with standard deviations is replaced by its largest one,
a curve without any has the factor 2. The weighted residual is `IWRES = sqrt(w) * r`, and the objective
of the fit is `cost = 1/2 * sum(IWRES ** 2)` over the training curves (`residuals`, `objective`).
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from hybridode.data.config import DataConfig
from hybridode.data.dataset import SyntheticData
from hybridode.data.studies import StudyData

#: the kinds whose curves enter the objective
COST_KINDS = ("training",)
#: weight factor of a curve which has no standard deviation: the weight of a coefficient of variation of 0.5
NO_SD_FACTOR = 2.0
#: kind of a curve when nothing is fitted and every curve is evaluated alike
ALL = "all"
#: the kinds of the fit of a published model, and `test` (patients which no decision used), in this order
KNOWN_KINDS = ("training", "validation", "test", "outlier")
#: the label of the one group of synthetic data which have no initial value with a few levels
ALL_TRAJECTORIES = "all trajectories"


@dataclass(frozen=True)
class Run:
    """One simulation: what is set in the model before it starts.

    Attributes:
        inputs: Inputs of the model which are set (covariates, body weight, baselines).
        changes: States or constants which are set at the start (the dose).
        start: Start time of the simulation.
    """

    inputs: Mapping[str, float]
    changes: Mapping[str, float]
    start: float


@dataclass(frozen=True, eq=False)
class FitData:
    """Measurements with everything needed to simulate, weight and group them.

    Attributes:
        name: Name of the data.
        simulated: Whether the measurements were simulated with the model itself, so that the
            truth is known: the values without noise and the parameters which generated them.
        observables: Names of the observables, the outputs of the model.
        labels: Study or dose group of every mapping, by name.
        kinds: The kinds of the curves.
        runs: The simulations.
        mappings: Name of every mapping: the series of a study, or the observable of a dose group.
        mapping_label: Index in `labels` of every mapping.
        curve_names: Name of every curve.
        curve_run: Index in `runs` of every curve.
        curve_observable: Index in `observables` of every curve.
        curve_mapping: Index in `mappings` of every curve.
        curve_kind: Index in `kinds` of every curve.
        curve_weight: Weight of every curve in the objective, the number of subjects its data
            stand for; one for a simulated patient.
        curve: Index of the curve of every point.
        time: Time of every point.
        value: Measured value of every point.
        sd: Standard deviation of the measurement; `nan` where the study gives none.
        truth: Simulated value without noise; `nan` where it is not known.
        published: The prediction which the authors of the model published for the point; `nan` where
            there is none.
        dropped: Curves which could not be taken over, with the reason.
    """

    name: str
    simulated: bool
    observables: tuple[str, ...]
    labels: tuple[str, ...]
    kinds: tuple[str, ...]
    runs: tuple[Run, ...]
    mappings: tuple[str, ...]
    mapping_label: np.ndarray
    curve_names: tuple[str, ...]
    curve_run: np.ndarray
    curve_observable: np.ndarray
    curve_mapping: np.ndarray
    curve_kind: np.ndarray
    curve_weight: np.ndarray
    curve: np.ndarray
    time: np.ndarray
    value: np.ndarray
    sd: np.ndarray
    truth: np.ndarray
    published: np.ndarray
    dropped: tuple[str, ...] = field(default=())

    def __len__(self) -> int:
        return len(self.value)

    @property
    def point_kind(self) -> np.ndarray:
        """Index in `kinds` of every point."""
        return self.curve_kind[self.curve]

    @property
    def point_observable(self) -> np.ndarray:
        """Index in `observables` of every point."""
        return self.curve_observable[self.curve]

    @property
    def point_mapping(self) -> np.ndarray:
        """Index in `mappings` of every point."""
        return self.curve_mapping[self.curve]

    @property
    def point_label(self) -> np.ndarray:
        """Index in `labels` of every point."""
        return self.mapping_label[self.point_mapping]

    @property
    def has_truth(self) -> bool:
        """Whether the values without noise are known."""
        return bool(np.isfinite(self.truth).any())

    def of_kinds(self, *kinds: str) -> "FitData":
        """The same data with only the points of the curves of these kinds, e.g. the training curves."""
        keep = self.kind_points(*kinds)
        return replace(
            self,
            curve=self.curve[keep],
            time=self.time[keep],
            value=self.value[keep],
            sd=self.sd[keep],
            truth=self.truth[keep],
            published=self.published[keep],
        )

    def of_observables(self, *names: str) -> "FitData":
        """The same data with only the points of these observables, e.g. those of one stage of a fit."""
        keep = np.isin(self.point_observable, [self.observables.index(name) for name in names])
        return replace(
            self,
            curve=self.curve[keep],
            time=self.time[keep],
            value=self.value[keep],
            sd=self.sd[keep],
            truth=self.truth[keep],
            published=self.published[keep],
        )

    def kind_points(self, *kinds: str) -> np.ndarray:
        """Mask of the points of curves of these kinds."""
        wanted = [self.kinds.index(kind) for kind in kinds if kind in self.kinds]
        return np.isin(self.point_kind, wanted)


def _ordered_kinds(found: Sequence[str]) -> tuple[str, ...]:
    """The kinds which occur: the known ones in their order, then others as they appear."""
    known = [kind for kind in KNOWN_KINDS if kind in found]
    return (*known, *(kind for kind in dict.fromkeys(found) if kind not in KNOWN_KINDS))


def _synthetic_rows(
    synthetic: SyntheticData, kinds: Mapping[str, str] | None
) -> tuple[dict[str, str], np.ndarray]:
    """The kind of every part of the split and the patients of the parts which are named."""
    split_kind = {split: ALL for split in np.unique(synthetic.split)} if kinds is None else dict(kinds)
    return split_kind, np.flatnonzero(np.isin(synthetic.split, list(split_kind)))


def synthetic_points(
    synthetic: SyntheticData, values: np.ndarray, kinds: Mapping[str, str] | None = None
) -> np.ndarray:
    """Values of the synthetic data at the points which `from_synthetic` makes of them, in their order.

    Args:
        synthetic: The synthetic data `from_synthetic` was called with.
        values: Values of the shape of `synthetic.y`, e.g. the prediction of a network.
        kinds: The same `kinds` as in the call of `from_synthetic`.

    Returns:
        The values of the measured points of the patients of the named parts, `(len(data),)`.
    """
    _, rows = _synthetic_rows(synthetic, kinds)
    return np.asarray(values)[rows][synthetic.mask[rows]]


def _trajectory_groups(
    synthetic: SyntheticData, config: DataConfig, rows: np.ndarray
) -> tuple[tuple[str, ...], np.ndarray]:
    """The label of every group of trajectories and the group of every trajectory.

    The levels of the first varying initial value with a `choice` distribution are the groups (the
    oral dose of apixaban); synthetic data without one are a single group.
    """
    for column, name in enumerate(synthetic.initial_names):
        if config.initial[name].kind == "choice":
            levels = np.unique(synthetic.x[rows, column])
            labels = tuple(f"{name} {level:g}" for level in levels)
            return labels, np.searchsorted(levels, synthetic.x[rows, column])
    return (ALL_TRAJECTORIES,), np.zeros(len(rows), dtype=int)


def from_synthetic(
    synthetic: SyntheticData,
    config: DataConfig,
    kinds: Mapping[str, str] | None = None,
    name: str | None = None,
) -> FitData:
    """The measurements of the patients of the synthetic data.

    A curve is one observable of one patient and a mapping is the curves of one group of patients and
    one observable; the groups are the levels of the initial value with a `choice` distribution, if
    there is one (see `_trajectory_groups`). The varying initial values are set at the start of a run
    and the covariates and the varying parameters are inputs of it; the parameters which the fit adjusts
    (`config.fit_parameters`) are no column of the synthetic data: they have one value for every patient, the
    fitted one. The standard deviation of a measurement is that of the error
    model of the data, which is known (zero in the regime `noise_free`), and the values without noise are
    the truth.

    Args:
        synthetic: The patients and their measurements.
        config: The data configuration they were generated with (names of the inputs, error model).
        kinds: Kind of the patients of each part of the split, e.g. `{"train": "training", "valid":
            "validation"}`; the patients of a part which is not named are left out. By default every
            patient is of kind `all`, as nothing is fitted.
        name: Name of the data, by default that of the case.
    """
    split_kind, rows = _synthetic_rows(synthetic, kinds)
    n_obs = len(synthetic.y_names)
    additive, proportional = config.noise(synthetic.y_names)
    labels, group_of = _trajectory_groups(synthetic, config, rows)
    kind_names = _ordered_kinds([split_kind[s] for s in synthetic.split[rows]])
    mapping_ids: dict[tuple[int, int], int] = {}
    runs, curve_names = [], []
    curve_run, curve_observable, curve_mapping, curve_kind = [], [], [], []
    for position, row in enumerate(rows):
        values = dict(zip(synthetic.x_names, synthetic.x[row], strict=True))
        inputs = {n: float(values[n]) for n in synthetic.parameter_names}
        changes = {n: float(values[n]) for n in synthetic.initial_names}
        runs.append(Run(inputs, changes, float(synthetic.times[0])))
        label = int(group_of[position])
        kind = kind_names.index(split_kind[str(synthetic.split[row])])
        for k, observable in enumerate(synthetic.y_names):
            mapping = mapping_ids.setdefault((label, k), len(mapping_ids))
            curve_run.append(position)
            curve_observable.append(k)
            curve_mapping.append(mapping)
            curve_kind.append(kind)
            curve_names.append(f"patient {row} | {observable}")
    mapping_keys = sorted(mapping_ids, key=mapping_ids.get)
    # the points which were measured
    present = synthetic.mask[rows]
    patient, step, observable = np.nonzero(present)
    values = synthetic.y[rows][present]
    truth = synthetic.y_clean[rows][present]
    return FitData(
        name=name or config.name,
        simulated=True,
        observables=tuple(synthetic.y_names),
        labels=labels,
        kinds=kind_names,
        runs=tuple(runs),
        mappings=tuple(synthetic.y_names[k] for _, k in mapping_keys),
        mapping_label=np.asarray([label for label, _ in mapping_keys], dtype=int),
        curve_names=tuple(curve_names),
        curve_run=np.asarray(curve_run, dtype=int),
        curve_observable=np.asarray(curve_observable, dtype=int),
        curve_mapping=np.asarray(curve_mapping, dtype=int),
        curve_kind=np.asarray(curve_kind, dtype=int),
        curve_weight=np.ones(len(curve_run)),
        curve=(patient * n_obs + observable).astype(np.int32),
        time=synthetic.times[step],
        value=values,
        sd=additive[observable] + proportional[observable] * np.abs(truth),
        truth=truth,
        published=np.full(len(values), np.nan),
    )


def from_studies(
    studies: StudyData,
    states: Collection[str] = (),
    keep_repeated: bool = False,
    name: str | None = None,
) -> FitData:
    """The measurements of published studies, one curve for every series of a study.

    A run is a treatment group, simulated once for all its series. The values of its conditions
    which are states of the model are set at the start, the others are inputs.

    Args:
        studies: The measurements and the conditions of the groups (`data.studies.load_studies`).
        states: Ids of the states of the model, which are set at the start and not as inputs.
        keep_repeated: Keep the groups which get a dose after the start. They cannot be simulated yet,
            so they are left out by default and named in `dropped`; the measures can still be computed
            from a prediction which was made elsewhere, such as the one of the authors.
        name: Name of the data, by default that of the first fit.
    """
    c = studies.columns
    fits = c["fit"] if "fit" in c else np.full(len(studies), "")
    by_curve: dict[tuple[str, str, str], list[int]] = {}
    for row, key in enumerate(zip(fits, c["study"], c["series"], strict=True)):
        by_curve.setdefault(key, []).append(row)
    several = len(set(fits)) > 1
    keep, dropped = [], []
    for key, index in by_curve.items():
        group = studies.groups[(key[1], str(c["group"][index[0]]))]
        label = f"{key[1]} | {key[2]}" + (f" ({key[0]})" if several else "")
        if group.repeated and not keep_repeated:
            dropped.append(f"{label}: the group gets doses after the start")
        else:
            keep.append((key, index, group))
    kind_names = _ordered_kinds([str(c["kind"][index[0]]) for _, index, _ in keep])
    study_names = tuple(dict.fromkeys(key[1] for key, _, _ in keep))
    observables = tuple(dict.fromkeys(str(c["observable"][index[0]]) for _, index, _ in keep))
    run_ids: dict[tuple[str, str], int] = {}
    runs, curve_names, mapping_label = [], [], []
    curve_run, curve_observable, curve_kind, curve_weight = [], [], [], []
    points: list[np.ndarray] = []
    for number, (key, index, group) in enumerate(keep):
        rid = run_ids.get((key[1], group.group))
        if rid is None:
            rid = run_ids[(key[1], group.group)] = len(runs)
            inputs = {n: v for n, v in group.initial.items() if n not in states}
            changes = {n: v for n, v in group.initial.items() if n in states}
            runs.append(Run(inputs, changes, group.start))
        label = f"{key[1]} | {key[2]}" + (f" ({key[0]})" if several else "")
        curve_names.append(label)
        mapping_label.append(study_names.index(key[1]))
        curve_run.append(rid)
        curve_observable.append(observables.index(str(c["observable"][index[0]])))
        curve_kind.append(kind_names.index(str(c["kind"][index[0]])))
        subjects = np.asarray(c["n"][index], dtype=float)
        subjects = subjects[np.isfinite(subjects)]
        # the weight of a curve is the number of subjects which stand behind all its points
        curve_weight.append(float(subjects.min()) if len(subjects) else 1.0)
        points.append(np.full(len(index), number, dtype=np.int32))
    order = np.concatenate([index for _, index, _ in keep]) if keep else np.zeros(0, dtype=int)
    return FitData(
        name=name or (studies.columns["fit"][0] if "fit" in c and len(studies) else "studies"),
        simulated=False,
        observables=observables,
        labels=study_names,
        kinds=kind_names,
        runs=tuple(runs),
        mappings=tuple(str(key[2]) for key, _, _ in keep),
        mapping_label=np.asarray(mapping_label, dtype=int),
        curve_names=tuple(curve_names),
        curve_run=np.asarray(curve_run, dtype=int),
        curve_observable=np.asarray(curve_observable, dtype=int),
        curve_mapping=np.arange(len(keep)),
        curve_kind=np.asarray(curve_kind, dtype=int),
        curve_weight=np.asarray(curve_weight, dtype=float),
        curve=np.concatenate(points) if points else np.zeros(0, dtype=np.int32),
        time=np.asarray(c["time"], dtype=float)[order],
        value=np.asarray(c["value"], dtype=float)[order],
        sd=np.asarray(c["sd"], dtype=float)[order],
        truth=np.full(len(order), np.nan),
        published=np.asarray(c["prediction"], dtype=float)[order],
        dropped=tuple(dropped),
    )


@dataclass(frozen=True)
class Residuals:
    """The residuals of a prediction and what they are made of.

    Attributes:
        curve_mean: Mean of the data of the curve of every point.
        weight: Weight of every point in the objective.
        weighted: The weighted residual `IWRES` of every point.
    """

    curve_mean: np.ndarray
    weight: np.ndarray
    weighted: np.ndarray


def residuals(data: FitData, prediction: np.ndarray) -> Residuals:
    """The normalized, weighted residuals of the points, as the objective of the fit defines them."""
    n_curves = len(data.curve_names)
    order = np.argsort(data.curve, kind="stable")
    starts = np.searchsorted(data.curve[order], np.arange(n_curves))
    count = np.bincount(data.curve, minlength=n_curves).astype(float)
    mean = np.bincount(data.curve, weights=data.value, minlength=n_curves) / np.maximum(count, 1)
    known = np.isfinite(data.sd) & (data.sd > 0)
    sd_sorted = np.where(known, data.sd, np.nan)[order]
    nonempty = count > 0
    largest = np.full(n_curves, np.nan)
    if len(order):
        largest[nonempty] = np.fmax.reduceat(sd_sorted, starts[nonempty])
    sd = np.where(known, data.sd, largest[data.curve])
    variation = np.where(np.isfinite(sd), np.abs(data.value) / sd, NO_SD_FACTOR)
    weight = (data.curve_weight[data.curve] / count[data.curve]) * variation
    curve_mean = mean[data.curve]
    with np.errstate(divide="ignore", invalid="ignore"):
        weighted = np.sqrt(weight) * (data.value - prediction) / curve_mean
    return Residuals(curve_mean=curve_mean, weight=weight, weighted=weighted)


def objective(data: FitData, prediction: np.ndarray, kinds: tuple[str, ...] = COST_KINDS) -> float:
    """The cost of the fit: half the sum of the squared weighted residuals of the curves of these kinds."""
    selected = data.kind_points(*kinds)
    return 0.5 * float(np.nansum(residuals(data, prediction).weighted[selected] ** 2))
