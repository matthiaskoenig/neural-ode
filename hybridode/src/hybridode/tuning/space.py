"""The search space of a study: what is varied, in which role, and the quasi-random sampler.

A round of `configs/tuning.toml` (`TuningConfig`, `read_tuning_config`, `read_tuning_rounds`) describes one
study: its goal, the budget, the quantities which are sampled (`[space."<table>.<key>"]`, named like the keys
of a network file), the quantities which are held at one value (`[fixed]`) and, where the scientific
question is a combination of several keys (an objective is a loss and a noise model), the `[[arms]]`.

The roles are separated as `04-model-tuning.md` 3.1 and 3.2 ask. The **scientific** values (a `choice` or
an `int` range of `[space]`, and the arms) are enumerated: every combination is one cell, in a fixed
order. The **nuisance** quantities are sampled from one scrambled Sobol sequence, and every cell gets
exactly that sequence, so that cells are compared at the same nuisance points. A study has
`trials_per_cell` trials in each cell (`trials` is the total without cells, or a prefix of the
trials of a larger budget); the trials are ordered so that every prefix covers all cells evenly.
"""

import itertools
import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from hybridode.data.config import ConfigError, toml_text
from hybridode.setup.config import VARIANTS
from hybridode.setup.variants import REGISTRY


def applies_to(key: str) -> tuple[str, ...] | None:
    """The variants which an option of the network, the training or the solver belongs to.

    Each variant declares the options which only some variants read (`VariantSpec.config_keys`); a study
    of another variant which samples or fixes such an option is wrong, not merely useless.
    `network.output_scale` is the free scale of the last layer of a network without a structural anchor: the
    hybrids F to I start from the mechanistic model with a zero last layer, a structural invariant
    (`04-model-tuning.md` 4.4).

    Returns:
        The ids of the variants which declare the key, or `None` if no variant declares it, which then
        belongs to every variant.
    """
    owners = tuple(name for name, spec in REGISTRY.items() if key in spec.config_keys)
    return owners or None


#: scientific: its effect is what is measured; nuisance: tuned so that the comparison is fair
ROLES = ("scientific", "nuisance")
#: `log` is uniform in the logarithm, `float` uniform, `int` uniform on the whole numbers
#: from `low` to `high`, `choice` one of `values` with the same probability
KINDS = ("log", "float", "int", "choice")
#: the kinds of a scientific quantity, which has a finite number of values to enumerate
ENUMERABLE = ("int", "choice")


@dataclass(frozen=True)
class Parameter:
    """One sampled quantity.

    Attributes:
        key: The quantity by its table and key in the network file, e.g. `training.learning_rate`.
        role: One of `ROLES`.
        kind: One of `KINDS`; a scientific quantity is `choice` or `int`, which can be enumerated.
        low: Smallest value, except for `choice`.
        high: Largest value, except for `choice`.
        values: The values of `choice`.
        variants: The variants the quantity is sampled for, all if empty (a quantity which belongs to
            one variant, such as the number of basis functions of C, is listed in one file with the others).
    """

    key: str
    role: str
    kind: str
    low: float | None = None
    high: float | None = None
    values: tuple = ()
    variants: tuple[str, ...] = ()


@dataclass(frozen=True)
class Arm:
    """One scientific setting which is a combination of keys, such as an objective.

    Attributes:
        name: The name of the arm in the figures and the record.
        values: Its keys and values, which replace those of the network file.
    """

    name: str
    values: dict[str, object]


@dataclass(frozen=True)
class Planned:
    """A trial before it runs.

    Attributes:
        values: Every quantity of the trial: the scientific values of the cell, the values of its arm and the
            nuisance values.
        cell: The index of the scientific cell (0 if there is none).
        arm: The name of its arm, `None` without arms.
    """

    values: dict[str, object]
    cell: int
    arm: str | None


@dataclass(frozen=True)
class TuningConfig:
    """A study, read from a round of `configs/tuning.toml` with `read_tuning_config`.

    Attributes:
        name: Name of the study, the start of its directory.
        goal: The one question the study answers.
        trials: Number of trials in total, `None` where the budget is `trials_per_cell`.
        trials_per_cell: Number of trials in each scientific cell, `None` where the budget is `trials`.
        arms: The scientific settings which combine keys; the cells are the arms times the other
            scientific quantities.
        time_limit: Seconds a trial may take, checked at the evaluations of the training,
            `None` for no limit.
        sampler_seed: Seed of the sampler; the same seed gives the same trials, and a larger
            budget extends the trials of a smaller one.
        space: The sampled quantities.
        fixed: Quantities held at one value in every trial, by the same keys; they are the
            caveat of the conclusion.
        consistency: The largest difference to a solve at a tenth of the tolerances (in units of the
            scale of the observables) which a solver setting may have to be chosen (`[decision]
            self_consistency`), `None` for a study which does not choose a solver setting.
        text: The text of the file, copied into the study.
    """

    name: str
    goal: str
    trials: int | None
    time_limit: float | None
    sampler_seed: int
    space: tuple[Parameter, ...]
    fixed: dict[str, object] = field(default_factory=dict)
    text: str = ""
    trials_per_cell: int | None = None
    arms: tuple[Arm, ...] = ()
    consistency: float | None = None


#: the tables a round of `configs/tuning.toml` has of its own; the tables `budget`, `fixed` and `space`
#: are shared with the top level of the file
ROUND_TABLES = ("budget", "fixed", "space", "decision", "arms")
SHARED_TABLES = ("budget", "fixed", "space")


def read_tuning_config(path: Path, name: str | None = None) -> TuningConfig:
    """Reads and checks one study: a file of one study, or one round of `configs/tuning.toml` by its name.

    Args:
        path: A file of one study, or the file of the rounds.
        name: The round of a file of rounds, e.g. `"04_capacity"`; none for a file of one study.

    Raises:
        ConfigError: A table or key is missing or has a value which cannot be used, or the round is not
            in the file.
    """
    path = Path(path)
    text = path.read_text()
    raw = tomllib.loads(text)
    if "rounds" not in raw:
        if name is not None:
            raise ConfigError(f"{path.name} has no [rounds]: it is the file of one study")
        return parse_tuning_config(text, path.name)
    if name is None:
        raise ConfigError(f"{path.name} has the rounds {list(raw['rounds'])}: name one")
    return _round(raw, name, path.name)


def read_tuning_rounds(path: Path) -> tuple[TuningConfig, ...]:
    """Reads and checks every round of `configs/tuning.toml`, in the order of the file.

    Raises:
        ConfigError: The file has no rounds, or a table or key of one is missing or cannot be used.
    """
    path = Path(path)
    raw = tomllib.loads(path.read_text())
    if not raw.get("rounds"):
        raise ConfigError(f"{path.name} has no [rounds]")
    return tuple(_round(raw, name, path.name) for name in raw["rounds"])


def _round(raw: dict, name: str, source: str) -> TuningConfig:
    """One round of the file of the rounds: its own tables on top of those which every round shares.

    The text of the study is the shared tables and the round written as the file of one study, which is what a
    study directory keeps; the comments of the file are not part of it.
    """
    unknown = sorted(set(raw) - {*SHARED_TABLES, "rounds"})
    if unknown:
        raise ConfigError(f"{source}: {unknown} are no tables of the top level (only {SHARED_TABLES})")
    if name not in raw["rounds"]:
        raise ConfigError(f"{source} has no round {name!r}: its rounds are {list(raw['rounds'])}")
    own = raw["rounds"][name]
    unknown = sorted(set(own) - {"goal", *ROUND_TABLES})
    if unknown:
        raise ConfigError(f"{source}: round {name} has {unknown}, its tables are {ROUND_TABLES}")
    study: dict[str, object] = {"name": name, "goal": own.get("goal", "")}
    for table in SHARED_TABLES:
        study[table] = {**raw.get(table, {}), **own.get(table, {})}
    for table in ("decision", "arms"):
        if table in own:
            study[table] = own[table]
    return parse_tuning_config(toml_text(study), name)


def parse_tuning_config(text: str, source: str = "tuning.toml") -> TuningConfig:
    """The study from the text of a file of one study, checked.

    Raises:
        ConfigError: A table or key is missing or has a value which cannot be used.
    """
    raw = tomllib.loads(text)
    try:
        budget = raw["budget"]
        if ("trials" in budget) == ("trials_per_cell" in budget):
            raise ConfigError("[budget] needs exactly one of `trials` and `trials_per_cell`")
        trials = int(budget["trials"]) if "trials" in budget else None
        per_cell = int(budget["trials_per_cell"]) if "trials_per_cell" in budget else None
        time_limit = float(budget["time_limit"]) if "time_limit" in budget else None
        if (trials if trials is not None else per_cell) < 1:
            raise ConfigError("[budget] trials must be at least 1")
        if time_limit is not None and time_limit < 0:
            raise ConfigError("[budget] time_limit must not be negative")
        space = tuple(_parameter(key, table) for key, table in raw.get("space", {}).items())
        arms = tuple(_arm(table) for table in raw.get("arms", []))
        fixed = dict(raw.get("fixed", {}))
        if not space and not arms:
            raise ConfigError("[space] needs at least one quantity")
        scientific = [parameter for parameter in space if parameter.role == "scientific"]
        if per_cell is not None and not scientific and not arms:
            raise ConfigError("[budget] trials_per_cell needs scientific quantities or arms: use `trials`")
        space_keys, arm_keys = {p.key for p in space}, {key for arm in arms for key in arm.values}
        both = sorted((space_keys | arm_keys) & set(fixed))
        if both:
            raise ConfigError(f"{both} are in [space] or [[arms]] and in [fixed]")
        if space_keys & arm_keys:
            raise ConfigError(f"{sorted(space_keys & arm_keys)} are in [space] and in [[arms]]")
        if len({arm.name for arm in arms}) != len(arms):
            raise ConfigError("[[arms]] names must differ")
        if len({tuple(sorted(arm.values)) for arm in arms}) > 1:
            raise ConfigError("every arm must set the same keys")
        decision = raw.get("decision", {})
        consistency = float(decision["self_consistency"]) if "self_consistency" in decision else None
        if consistency is not None and consistency <= 0:
            raise ConfigError("[decision] self_consistency must be positive")
        return TuningConfig(
            name=str(raw["name"]),
            consistency=consistency,
            goal=str(raw["goal"]),
            trials=trials,
            trials_per_cell=per_cell,
            arms=arms,
            time_limit=time_limit,
            sampler_seed=int(budget.get("sampler_seed", 0)),
            space=space,
            fixed=fixed,
            text=text,
        )
    except KeyError as error:
        raise ConfigError(f"{source}: missing {error}") from error


def override_budget(
    base: TuningConfig,
    trials: int | None = None,
    time_limit: float | None = None,
    trials_per_cell: int | None = None,
) -> TuningConfig:
    """The study with another budget, which is what makes a walk-through quick.

    Only the number of trials (in total, or in each cell) and the time of a trial change. The search space,
    the roles and the fixed quantities are the scientific statement of a round and stay as the file has them;
    the text of the result is the text of the file with the lines of `[budget]` replaced, comments kept. A
    study budgeted by `trials_per_cell` takes `trials_per_cell`, or `trials` as a prefix of its trials.

    Raises:
        ConfigError: The budget cannot be used.
    """
    text = base.text
    if trials_per_cell is not None and base.trials_per_cell is None:
        raise ConfigError("this study has a total budget `trials`: it has no cells to count in")
    for key, value in (("trials", trials), ("trials_per_cell", trials_per_cell), ("time_limit", time_limit)):
        if value is None:
            continue
        shown = f"{float(value):g}" if key == "time_limit" else str(int(value))
        text, count = re.subn(rf"^{key}\s*=\s*[^#\n]*", f"{key} = {shown} ", text, flags=re.MULTILINE)
        if count == 0:
            text = text.replace("[budget]\n", f"[budget]\n{key} = {shown}\n", 1)
    if trials is not None and base.trials_per_cell is not None and trials_per_cell is None:
        # a total on top of the trials of each cell: the trials of the smaller budget are a prefix
        text = re.sub(r"^trials_per_cell\s*=\s*[^#\n]*\n", "", text, flags=re.MULTILINE)
    return parse_tuning_config(text, base.name)


def _arm(table: dict) -> Arm:
    """An arm of the file, checked: a name and at least one quantity with its table."""
    values = {key: _plain(value) for key, value in table.items() if key != "name"}
    if "name" not in table or not values:
        raise ConfigError("[[arms]] needs a `name` and at least one quantity")
    if any("." not in key for key in values):
        raise ConfigError("[[arms]] quantities need their table, e.g. 'training.loss'")
    return Arm(str(table["name"]), values)


def _parameter(key: str, table: dict) -> Parameter:
    """A sampled quantity from its table of the file, checked."""
    if "." not in key:
        raise ConfigError(f"[space] {key!r} needs its table, e.g. 'training.{key}'")
    role, kind = table.get("role"), table.get("kind")
    if role not in ROLES:
        raise ConfigError(f"[space.{key}] role must be one of {ROLES}")
    if kind not in KINDS:
        raise ConfigError(f"[space.{key}] kind must be one of {KINDS}")
    if role == "scientific" and kind not in ENUMERABLE:
        raise ConfigError(
            f"[space.{key}] a scientific quantity is enumerated: kind must be one of {ENUMERABLE}"
        )
    variants = tuple(table.get("variants", ()))
    unknown = [name for name in variants if name not in VARIANTS]
    if unknown:
        raise ConfigError(f"[space.{key}] variants {unknown} are not variants of the thesis")
    if kind == "choice":
        values = tuple(table.get("values", ()))
        if not values:
            raise ConfigError(f"[space.{key}] choice needs values")
        return Parameter(key, role, kind, values=values, variants=variants)
    low, high = table.get("low"), table.get("high")
    if low is None or high is None or not low < high:
        raise ConfigError(f"[space.{key}] needs low < high")
    if kind == "log" and low <= 0:
        raise ConfigError(f"[space.{key}] a logarithmic range needs low > 0")
    if kind == "int" and not (isinstance(low, int) and isinstance(high, int)):
        raise ConfigError(f"[space.{key}] an integer range needs whole numbers")
    return Parameter(key, role, kind, low=low, high=high, variants=variants)


def _misplaced(config: TuningConfig, variant: str) -> list[tuple[str, tuple[str, ...]]]:
    """The quantities of a round which do not belong to the variant, with the variants they belong to."""
    chosen = (p for p in config.space if not p.variants or variant in p.variants)
    used = [
        *(p.key for p in chosen),
        *config.fixed,
        *(key for arm in config.arms for key in arm.values),
    ]
    return [
        (key, owners) for key in used if (owners := applies_to(key)) is not None and variant not in owners
    ]


def round_applies(config: TuningConfig, variant: str) -> bool:
    """Whether a round of the tuning is one of the variant, such as the numerics round for a solver only."""
    return not _misplaced(config, variant)


def applicable(config: TuningConfig, variant: str | None = None) -> tuple[Parameter, ...]:
    """The quantities of the space which are sampled for a variant.

    Raises:
        ConfigError: A quantity which does not belong to the variant is sampled, fixed or part of an arm
            (see `applies_to`), such as a free output scale for a hybrid, which starts from the mechanistic
            model by construction.
    """
    if variant is None:
        return config.space
    if variant not in VARIANTS:
        raise ConfigError(f"{variant!r} is not a variant of the thesis")
    for key, owners in _misplaced(config, variant):
        raise ConfigError(f"{key} does not apply to {variant}: it belongs to {list(owners)}")
    return tuple(p for p in config.space if not p.variants or variant in p.variants)


def _levels(parameter: Parameter) -> list[object]:
    """The values of a scientific quantity, in the order of the file."""
    if parameter.kind == "choice":
        return [_plain(value) for value in parameter.values]
    return list(range(int(parameter.low), int(parameter.high) + 1))


def cells(config: TuningConfig, variant: str | None = None) -> list[tuple[str | None, dict[str, object]]]:
    """The scientific cells: every combination of the arms and the scientific values, in a fixed order.

    The arms run slowest, then the scientific quantities in the order of the file, the last fastest. Without
    scientific quantities and arms there is one cell without values.

    Returns:
        `(arm name, values)` of each cell; the values hold the keys of the arm and the scientific quantities.
    """
    scientific = [p for p in applicable(config, variant) if p.role == "scientific"]
    arms = list(config.arms) or [None]
    combinations = itertools.product(*(_levels(p) for p in scientific))
    return [
        (
            None if arm is None else arm.name,
            ({} if arm is None else dict(arm.values))
            | {p.key: value for p, value in zip(scientific, combination, strict=True)},
        )
        for arm, combination in itertools.product(arms, combinations)
    ]


def n_trials(config: TuningConfig, variant: str | None = None) -> int:
    """The number of trials of a study of a variant: the total, or the trials of each cell times the cells."""
    if config.trials is not None:
        return config.trials
    nuisance = any(p.role == "nuisance" for p in applicable(config, variant))
    return len(cells(config, variant)) * (config.trials_per_cell if nuisance else 1)


def plan(config: TuningConfig, variant: str | None = None) -> list[Planned]:
    """The trials of a study in the order they run: the scientific cells, the nuisance values from Sobol.

    Every scientific cell gets the same points of the sequence, so cells are compared at the same
    nuisance values. Trial `i` is point `i // n_cells` of the sequence in cell `i % n_cells`: every cell has
    its first point after the first `n_cells` trials, so a study can be stopped or extended at any trial, the
    first trials are the same whatever the budget, and a study with fewer trials is a prefix of one with more.
    """
    nuisance = [p for p in applicable(config, variant) if p.role == "nuisance"]
    grid = cells(config, variant)
    total = n_trials(config, variant)
    n_points = math.ceil(total / len(grid))
    if nuisance:
        sobol = qmc.Sobol(len(nuisance), scramble=True, seed=config.sampler_seed)
        points = sobol.random_base2(max(math.ceil(math.log2(n_points)), 0))[:n_points]
        sampled = [{p.key: _value(p, float(u)) for p, u in zip(nuisance, row, strict=True)} for row in points]
    else:
        sampled = [{}]
    return [
        Planned(
            grid[i % len(grid)][1] | sampled[(i // len(grid)) % len(sampled)],
            i % len(grid),
            grid[i % len(grid)][0],
        )
        for i in range(total)
    ]


def sample(config: TuningConfig, variant: str | None = None) -> list[dict[str, object]]:
    """The values of the quantities in every trial (see `plan`)."""
    return [trial.values for trial in plan(config, variant)]


def _value(parameter: Parameter, u: float) -> object:
    """The value of a quantity at the position `u` in [0, 1) of its range."""
    if parameter.kind == "choice":
        return _plain(parameter.values[min(int(u * len(parameter.values)), len(parameter.values) - 1)])
    low, high = float(parameter.low), float(parameter.high)
    if parameter.kind == "log":
        return float(np.exp(np.log(low) + u * (np.log(high) - np.log(low))))
    if parameter.kind == "int":
        return min(int(low + u * (high - low + 1)), int(high))
    return low + u * (high - low)


def _plain(value: object) -> object:
    """A value of the file as plain Python, lists included."""
    return list(value) if isinstance(value, list | tuple) else value
