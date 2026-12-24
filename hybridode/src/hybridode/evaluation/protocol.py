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
    """The classical PK/PD measures against the measured points, and their thresholds.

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
    """The measures against the truth of simulated data.

    Attributes:
        skill_references: The models the skill is measured against, of `SKILL_REFERENCES`.
        extrapolation_factor: The extrapolation reaches this many window lengths beyond the sampling window,
            unless the data file sets the end (`[extrapolation] stop`).
        extrapolation_points: The number of times beyond the window at which the error is measured.
    """

    skill_references: tuple[str, ...]
    extrapolation_factor: float
    extrapolation_points: int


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
    """The thresholds of the verdicts of a report on the claims of `05-evaluation.md` (Table 5.5).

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
    """The whole protocol: `seeds`, the three layers, the uncertainty and the claims, and the file's text."""

    seeds: Seeds
    layer1: Layer1
    layer2: Layer2
    solver: SolverChecks
    surrogates: SurrogateChecks
    hybrids: HybridChecks
    uncertainty: Uncertainty
    claims: Claims
    text: str


@cache
def default_protocol() -> Protocol:
    """The protocol of the repository, read once: what the measures use unless they are told otherwise."""
    return read_protocol()


def _floats(values: list) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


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
        protocol = Protocol(
            seeds=Seeds(tuple(int(value) for value in raw["seeds"]["values"])),
            layer1=Layer1(
                floor_factor=float(layer1["floor_factor"]),
                fold_factors=_floats(layer1["fold_factors"]),
                coverage_sd=_floats(layer1["coverage_sd"]),
                measures=tuple(
                    Measure(table["label"], table["key"], table.get("format", ".3f"))
                    for table in layer1["measures"]
                ),
                checks=tuple(Measure(table["label"], table["key"]) for table in layer1["checks"]),
            ),
            layer2=Layer2(
                skill_references=tuple(layer2["skill_references"]),
                extrapolation_factor=float(layer2["extrapolation_factor"]),
                extrapolation_points=int(layer2["extrapolation_points"]),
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
