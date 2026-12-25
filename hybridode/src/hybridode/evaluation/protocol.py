"""The evaluation protocol, read from `configs/evaluation.toml`.

The measures and thresholds which are fixed in advance and shared by every variant: the fresh seeds of the
final evaluation, the fold errors and the coverage of layer 1, the references and horizons of layer 2, the
checks of layer 3 and the nominal levels of the uncertainty. One file is the only source of every number
in it; the code which computes a measure, the report of a run and the walk-throughs read it, and none of
them has a copy.
"""

import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from hybridode.data.config import ConfigError

#: the file of the repository, next to the data files in `configs/`
PROTOCOL_PATH = Path(__file__).resolve().parents[3] / "configs" / "evaluation.toml"

#: the models the skill can be measured against
SKILL_REFERENCES = ("oracle", "mechanistic")

#: the evaluation domains of a measure: where in time it is evaluated
DOMAINS = {
    "M": "the measured points, under the observation mask",
    "G": "the full sampling grid, missing samples included",
    "D": "the dense grid between the sampling times, inside the window",
    "E": "the horizon beyond the sampling window",
}
#: what a measure belongs to: one observable, or the system as a whole
SCOPES = ("observable", "system")
#: what a row of the matrix needs to be shown: nothing, measurements which differ from the truth
#: (left out in the regime `noise_free`, where the row repeats the one against the truth), or the
#: comparison with a calibrated mechanistic model
REQUIREMENTS = ("", "noisy", "mechanistic")
#: the thresholds a family of rows is repeated over, by the key of `[layer1]` which holds them
FAMILIES = ("fold_factors", "coverage_sd")
#: the families the figures of a report are shown under, in this order, with their headings
FIGURE_SECTIONS = {
    "layer1": "Layer 1: classical PK/PD",
    "layer2": "Layer 2: machine learning",
    "uncertainty": "Uncertainty",
    "layer3": "Layer 3: model- and system-specific",
}


@dataclass(frozen=True)
class Measure:
    """A column of the table of layer 1.

    Attributes:
        label: The heading of the column.
        key: The path of the measure in the metrics of an observable, e.g. `fold.gmfe`.
        format: How a number is shown, a format specification.
    """

    label: str
    key: str
    format: str = ".3f"


@dataclass(frozen=True)
class Metric:
    """One row of the evaluation matrix: what is measured, against what, and where in time.

    Attributes:
        layer: 1 classical pharmacometrics, 2 machine learning, 3 model and system diagnostics.
        label: The name of the row in the tables of the reports.
        key: The name of the number in the metrics, e.g. `gmfe`; a key may hold a dot itself
            (`within_1.25`), so the table it sits in is `group` and never part of the key.
        group: The table of the metrics the number sits in, e.g. `fold`; empty where it sits
            next to the others.
        format: How the number is shown, a format specification.
        reference: What the prediction is compared with: `observations`, `truth`, `generating model`,
            `mechanistic model`, `error model`, `invariant`, `constraint` or `cycles`.
        domain: Where it is evaluated, a key of `DOMAINS`.
        scope: `observable` for a row of the table of an observable, `system` for a measure of the
            system as a whole, which belongs to no single observable.
        requires: What the row needs to be shown, one of `REQUIREMENTS`.
    """

    layer: int
    label: str
    key: str
    format: str
    reference: str
    domain: str
    group: str = ""
    scope: str = "observable"
    requires: str = ""

    @property
    def path(self) -> tuple[str, ...]:
        """The steps to the number in the nested metrics of a run."""
        return (self.group, self.key) if self.group else (self.key,)

    @property
    def flat(self) -> str:
        """The path as one string, as the summary of the final runs has it."""
        return ".".join(self.path)

    @property
    def cell(self) -> str:
        """The cell of the column `reference / domain`."""
        return f"{self.reference} / {self.domain}"


@dataclass(frozen=True)
class FigureSpec:
    """One diagnostic figure, which a report shows where the runs have it.

    Attributes:
        label: The file without its suffix, e.g. `goodness_of_fit`.
        section: The family it is shown under, a key of `FIGURE_SECTIONS`.
        caption: Its title, with `{seed}` for the seed of the run it comes from and `{runs}` for the
            number of final runs.
        description: How to read it: what it shows, and what a good and a bad model look like.
    """

    label: str
    section: str
    caption: str
    description: str


@dataclass(frozen=True)
class Seeds:
    """The fresh seeds of the final evaluation.

    Attributes:
        values: One seed for each of the `R` models, the same for every variant.
    """

    values: tuple[int, ...]

    @property
    def count(self) -> int:
        """The number `R` of models."""
        return len(self.values)


@dataclass(frozen=True)
class Layer1:
    """Classical pharmacometric metrics and shared thresholds for measured points.

    Attributes:
        floor_factor: A measurement below this many times the additive noise enters no ratio.
        fold_factors: The factors of the shares within a fold error.
        coverage_sd: The widths of the coverage, in standard deviations.
        measures: The columns of the table of layer 1.
        checks: The checks of the structure of a prediction.
    """

    floor_factor: float
    fold_factors: tuple[float, ...]
    coverage_sd: tuple[float, ...]
    measures: tuple[Measure, ...]
    checks: tuple[Measure, ...]


@dataclass(frozen=True)
class Layer2:
    """Predictive accuracy, generalization and uncertainty across references.

    Attributes:
        skill_references: The models the skill is measured against, of `SKILL_REFERENCES`.
        extrapolation_factor: The extrapolation reaches this many window lengths beyond the sampling window,
            unless the data file sets the end (`[extrapolation] stop`).
        extrapolation_points: The number of times beyond the window at which the error is measured.
        dense_subdivisions: Into how many parts every gap between neighbouring sampling times is split
            for the dense grid (domain `D`); the error there is measured at the new interior points only,
            so it says what the prediction does between the sampling times.
    """

    skill_references: tuple[str, ...]
    extrapolation_factor: float
    extrapolation_points: int
    dense_subdivisions: int


@dataclass(frozen=True)
class SolverChecks:
    """The checks of a model which solves an ODE.

    Attributes:
        tolerance_factor: The numerical error is the change at tolerances this many times stricter.
        swap_solver: The second solver of the swap test.
        counted_patients: How many patients are solved one at a time to count the evaluations.
    """

    tolerance_factor: float
    swap_solver: str
    counted_patients: int


@dataclass(frozen=True)
class SurrogateChecks:
    """The checks of a surrogate, and the speed against the mechanistic model.

    Attributes:
        speed_repeats: The time of a prediction is the shortest of this many repeats.
        mass_balance_tolerance: A mass balance is violated above this share of the dose.
        violations_shown: How many violating trajectories the figure shows at most.
    """

    speed_repeats: int
    mass_balance_tolerance: float
    violations_shown: int


@dataclass(frozen=True)
class HybridChecks:
    """The tolerances of the recovery of parameters and of the plausibility of a learned law.

    Attributes:
        recovery_fold: A run recovers the parameters if each is within this fold of the generating value.
        monotonicity_tolerance: A law is monotone if it falls by less than this share of its range.
        probe_margin: How far beyond the range of the data a learned term is probed, in units of the range.
    """

    recovery_fold: float
    monotonicity_tolerance: float
    probe_margin: float


@dataclass(frozen=True)
class Uncertainty:
    """The scoring of predictive intervals.

    Attributes:
        nominal_levels: The nominal coverage levels of the calibration curve and of the interval width.
        parameter_draws: How many parameter vectors are drawn from the Fisher covariance of the mechanistic
            model to propagate its parameter uncertainty into the prediction.
        draw_seed: The seed of those draws.
    """

    nominal_levels: tuple[float, ...]
    parameter_draws: int
    draw_seed: int


@dataclass(frozen=True)
class Claims:
    """The thresholds of the verdicts of a report on the claims of the thesis.

    Attributes:
        reproduction_nrmse: A surrogate reproduces the mechanistic model if the normalized RMSE against the
            truth of every observable is at most this.
        solver_difference: A model is independent of its solver if the largest change of its prediction at
            stricter tolerances is at most this, in units of the scale of the observables.
        coverage_tolerance: The intervals are calibrated if the coverage of every nominal level is within
            this of the level.
        recovery_q: The parameters are recovered if the recovery rate is at least this.
        extrapolation_ratio: A model extrapolates if its normalized error beyond the window is at most this
            many times its error on the curve inside the window.
    """

    reproduction_nrmse: float
    solver_difference: float
    coverage_tolerance: float
    recovery_q: float
    extrapolation_ratio: float


@dataclass(frozen=True)
class Protocol:
    """The whole protocol: `seeds`, the three layers, the uncertainty and the claims, and the file's text.

    `metrics` is the evaluation matrix: every row of every table of a report, with its family, its
    reference and its domain, and `figures` are the figures of a report with how to read them. The
    tables, the figures and the walk-throughs read them, so a measure and a figure are described in one
    place.
    """

    seeds: Seeds
    layer1: Layer1
    layer2: Layer2
    solver: SolverChecks
    surrogates: SurrogateChecks
    hybrids: HybridChecks
    uncertainty: Uncertainty
    claims: Claims
    metrics: tuple[Metric, ...]
    figures: tuple[FigureSpec, ...]
    text: str

    def rows(self, noise_free: bool = False, scope: str = "observable") -> tuple[Metric, ...]:
        """The rows of the matrix which apply, in the order of the file, the layers first.

        Args:
            noise_free: Whether the measurements are the truth: a row against the observations then
                repeats the row against the truth and is shown once (`requires = "noisy"`).
            scope: `observable` or `system`.
        """
        return tuple(
            metric
            for metric in self.metrics
            if metric.scope == scope
            and not (noise_free and metric.requires == "noisy")
            and not (metric.requires == "mechanistic" and "mechanistic" not in self.layer2.skill_references)
        )


@cache
def default_protocol() -> Protocol:
    """The protocol of the repository, read once: what the measures use unless they are told otherwise."""
    return read_protocol()


def _floats(values: list) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


def _metrics(tables: list[dict], layer1: Layer1) -> tuple[Metric, ...]:
    """The rows of the evaluation matrix, the layers in order.

    A row with `values` is a family: it is repeated over the thresholds of `[layer1]` which `values`
    names, and `{value:g}` of its `label` and its `key` becomes the threshold.

    Raises:
        ConfigError: A row misses a key or names an unknown domain, scope, requirement or family.
    """
    rows: list[Metric] = []
    for table in tables:
        family = table.get("values")
        if family is not None and family not in FAMILIES:
            raise ConfigError(f"a row of [[metrics]] repeats over {family!r}, which is no key of {FAMILIES}")
        thresholds = getattr(layer1, family) if family is not None else (None,)
        for value in thresholds:
            fields = {} if value is None else {"value": value}
            rows.append(
                Metric(
                    layer=int(table["layer"]),
                    label=table["label"].format(**fields),
                    key=table["key"].format(**fields),
                    format=str(table.get("format", ".4g")),
                    reference=str(table["reference"]),
                    domain=str(table["domain"]),
                    group=str(table.get("group", "")),
                    scope=str(table.get("scope", "observable")),
                    requires=str(table.get("requires", "")),
                )
            )
    for row in rows:
        if row.layer not in (1, 2, 3) or row.domain not in DOMAINS:
            raise ConfigError(f"[[metrics]] {row.key}: the layer must be 1, 2 or 3 and the domain of DOMAINS")
        if row.scope not in SCOPES or row.requires not in REQUIREMENTS:
            raise ConfigError(
                f"[[metrics]] {row.key}: the scope must be one of {SCOPES} and the requirement "
                f"one of {REQUIREMENTS}"
            )
    keys = [(row.scope, row.flat) for row in rows]
    if len(set(keys)) != len(keys):
        raise ConfigError("[[metrics]] a measure is listed twice")
    return tuple(sorted(rows, key=lambda row: row.layer))


def _figures(tables: list[dict]) -> tuple[FigureSpec, ...]:
    """The figures of a report, the families in the order of `FIGURE_SECTIONS`.

    Raises:
        ConfigError: A figure is listed twice, names an unknown section or says not how to read it.
    """
    figures = [
        FigureSpec(*(str(table[key]) for key in ("label", "section", "caption", "description")))
        for table in tables
    ]
    for figure in figures:
        if figure.section not in FIGURE_SECTIONS or not figure.description:
            raise ConfigError(
                f"[[figures]] {figure.label}: the section must be one of {tuple(FIGURE_SECTIONS)} "
                "and the description must not be empty"
            )
    if len({figure.label for figure in figures}) != len(figures):
        raise ConfigError("[[figures]] a figure is listed twice")
    order = list(FIGURE_SECTIONS)
    return tuple(sorted(figures, key=lambda figure: order.index(figure.section)))


def read_protocol(path: Path | None = None) -> Protocol:
    """Reads and checks the protocol; by default the file of the repository.

    Raises:
        ConfigError: The file does not exist, a table or key is missing or has a value which cannot be used,
            or a measure has a threshold which the file does not list.
    """
    path = PROTOCOL_PATH if path is None else Path(path)
    if not path.is_file():
        raise ConfigError(f"{path} does not exist: pass the evaluation file `configs/evaluation.toml`")
    text = path.read_text()
    raw = tomllib.loads(text)
    try:
        layer1, layer2, layer3 = raw["layer1"], raw["layer2"], raw["layer3"]
        thresholds = Layer1(
            floor_factor=float(layer1["floor_factor"]),
            fold_factors=_floats(layer1["fold_factors"]),
            coverage_sd=_floats(layer1["coverage_sd"]),
            measures=tuple(
                Measure(table["label"], table["key"], table.get("format", ".3f"))
                for table in layer1["measures"]
            ),
            checks=tuple(Measure(table["label"], table["key"]) for table in layer1["checks"]),
        )
        protocol = Protocol(
            seeds=Seeds(tuple(int(value) for value in raw["seeds"]["values"])),
            layer1=thresholds,
            layer2=Layer2(
                skill_references=tuple(layer2["skill_references"]),
                extrapolation_factor=float(layer2["extrapolation_factor"]),
                extrapolation_points=int(layer2["extrapolation_points"]),
                dense_subdivisions=int(layer2["dense_subdivisions"]),
            ),
            solver=SolverChecks(
                tolerance_factor=float(layer3["solver"]["tolerance_factor"]),
                swap_solver=str(layer3["solver"]["swap_solver"]),
                counted_patients=int(layer3["solver"]["counted_patients"]),
            ),
            surrogates=SurrogateChecks(
                speed_repeats=int(layer3["surrogates"]["speed_repeats"]),
                mass_balance_tolerance=float(layer3["surrogates"]["mass_balance_tolerance"]),
                violations_shown=int(layer3["surrogates"]["violations_shown"]),
            ),
            hybrids=HybridChecks(
                recovery_fold=float(layer3["hybrids"]["recovery_fold"]),
                monotonicity_tolerance=float(layer3["hybrids"]["monotonicity_tolerance"]),
                probe_margin=float(layer3["hybrids"]["probe_margin"]),
            ),
            uncertainty=Uncertainty(
                _floats(raw["uncertainty"]["nominal_levels"]),
                int(raw["uncertainty"]["parameter_draws"]),
                int(raw["uncertainty"]["draw_seed"]),
            ),
            claims=Claims(
                reproduction_nrmse=float(raw["claims"]["reproduction_nrmse"]),
                solver_difference=float(raw["claims"]["solver_difference"]),
                coverage_tolerance=float(raw["claims"]["coverage_tolerance"]),
                recovery_q=float(raw["claims"]["recovery_q"]),
                extrapolation_ratio=float(raw["claims"]["extrapolation_ratio"]),
            ),
            metrics=_metrics(raw["metrics"], thresholds),
            figures=_figures(raw["figures"]),
            text=text,
        )
        count = int(raw["seeds"]["count"])
    except KeyError as error:
        raise ConfigError(f"{path.name}: missing {error}") from error
    _check(protocol, count, path.name)
    return protocol


def _check(protocol: Protocol, count: int, name: str) -> None:
    """Raises `ConfigError` for a value which cannot be used."""
    seeds, layer1 = protocol.seeds, protocol.layer1
    if count != seeds.count or len(set(seeds.values)) != seeds.count or seeds.count < 1:
        raise ConfigError(f"{name}: [seeds] count must be the number of different values in the list")
    if layer1.floor_factor < 0 or any(value <= 1 for value in layer1.fold_factors):
        raise ConfigError(f"{name}: the floor must not be negative and the fold factors must be above 1")
    if not layer1.coverage_sd or any(value <= 0 for value in layer1.coverage_sd):
        raise ConfigError(f"{name}: the widths of the coverage must be positive")
    if any(reference not in SKILL_REFERENCES for reference in protocol.layer2.skill_references):
        raise ConfigError(f"{name}: [layer2] skill_references must be from {SKILL_REFERENCES}")
    if protocol.layer2.extrapolation_factor <= 0 or protocol.solver.tolerance_factor <= 1:
        raise ConfigError(f"{name}: the extrapolation must be positive and the tolerances stricter (above 1)")
    if protocol.layer2.extrapolation_points < 1:
        raise ConfigError(f"{name}: [layer2] extrapolation_points must be at least 1")
    if protocol.layer2.dense_subdivisions < 2:
        raise ConfigError(
            f"{name}: [layer2] dense_subdivisions must be at least 2, so that the dense grid has points "
            "between the sampling times"
        )
    if protocol.solver.counted_patients < 1 or protocol.surrogates.speed_repeats < 1:
        raise ConfigError(f"{name}: the counted patients and the repeats must be at least 1")
    if protocol.hybrids.recovery_fold <= 1:
        raise ConfigError(f"{name}: [layer3.hybrids] recovery_fold must be above 1")
    if protocol.uncertainty.parameter_draws < 2:
        raise ConfigError(f"{name}: [uncertainty] parameter_draws must be at least 2")
    if any(not 0 < level < 1 for level in protocol.uncertainty.nominal_levels):
        raise ConfigError(f"{name}: the nominal levels must be between 0 and 1")
    claims = protocol.claims
    if min(claims.reproduction_nrmse, claims.solver_difference, claims.coverage_tolerance) <= 0:
        raise ConfigError(f"{name}: [claims] the tolerances must be positive")
    if not 0 < claims.recovery_q <= 1 or claims.extrapolation_ratio < 1:
        raise ConfigError(f"{name}: [claims] recovery_q must be in (0, 1] and extrapolation_ratio at least 1")
    keys = [measure.key for measure in layer1.measures]
    if len(set(keys)) != len(keys):
        raise ConfigError(f"{name}: a measure is listed twice")
    known = {f"fold.within_{value:g}" for value in layer1.fold_factors} | {
        f"coverage_{value:g}sd" for value in layer1.coverage_sd
    }
    for key in keys:
        if key.startswith(("fold.within_", "coverage_")) and key not in known:
            raise ConfigError(f"{name}: {key} needs its threshold in [layer1] fold_factors or coverage_sd")
