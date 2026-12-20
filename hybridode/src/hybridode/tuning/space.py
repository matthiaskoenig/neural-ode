"""The search space of a study: what is varied, in which role, and the quasi-random sampler.

A file of `configs/tuning/` (`TuningConfig`, `read_tuning_config`) describes one study: its goal, the
budget, the quantities which are sampled (`[space."<table>.<key>"]`, named like the keys of a network
file) and the quantities which are held at one value (`[fixed]`).
"""

import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from hybridode.data.config import ConfigError

#: scientific: its effect is what is measured; nuisance: tuned so that the comparison is fair
ROLES = ("scientific", "nuisance")
#: `log` is uniform in the logarithm, `float` uniform, `int` uniform on the whole numbers
#: from `low` to `high`, `choice` one of `values` with the same probability
KINDS = ("log", "float", "int", "choice")


@dataclass(frozen=True)
class Parameter:
    """One sampled quantity.

    Attributes:
        key: The quantity by its table and key in the network file, e.g. `training.learning_rate`.
        role: One of `ROLES`.
        kind: One of `KINDS`.
        low: Smallest value, except for `choice`.
        high: Largest value, except for `choice`.
        values: The values of `choice`.
    """

    key: str
    role: str
    kind: str
    low: float | None = None
    high: float | None = None
    values: tuple = ()


@dataclass(frozen=True)
class TuningConfig:
    """A study, read from a file of `configs/tuning/` with `read_tuning_config`.

    Attributes:
        name: Name of the study, the start of its directory.
        goal: The one question the study answers.
        trials: Number of trials.
        time_limit: Seconds a trial may take, checked at the evaluations of the training,
            `None` for no limit.
        sampler_seed: Seed of the sampler; the same seed gives the same trials, and a larger
            budget extends the trials of a smaller one.
        space: The sampled quantities.
        fixed: Quantities held at one value in every trial, by the same keys; they are the
            caveat of the conclusion.
        text: The text of the file, copied into the study.
    """

    name: str
    goal: str
    trials: int
    time_limit: float | None
    sampler_seed: int
    space: tuple[Parameter, ...]
    fixed: dict[str, object] = field(default_factory=dict)
    text: str = ""


def read_tuning_config(path: Path) -> TuningConfig:
    """Reads and checks a file of `configs/tuning/`.

    Raises:
        ConfigError: A table or key is missing or has a value which cannot be used.
    """
    path = Path(path)
    return parse_tuning_config(path.read_text(), path.name)


def parse_tuning_config(text: str, source: str = "tuning.toml") -> TuningConfig:
    """The study from the text of a file of `configs/tuning/`, checked.

    Raises:
        ConfigError: A table or key is missing or has a value which cannot be used.
    """
    raw = tomllib.loads(text)
    try:
        budget = raw["budget"]
        trials = int(budget["trials"])
        time_limit = float(budget["time_limit"]) if "time_limit" in budget else None
        if trials < 1:
            raise ConfigError("[budget] trials must be at least 1")
        if time_limit is not None and time_limit < 0:
            raise ConfigError("[budget] time_limit must not be negative")
        space = tuple(_parameter(key, table) for key, table in raw["space"].items())
        fixed = dict(raw.get("fixed", {}))
        if not space:
            raise ConfigError("[space] needs at least one quantity")
        both = sorted({parameter.key for parameter in space} & set(fixed))
        if both:
            raise ConfigError(f"{both} are in [space] and in [fixed]")
        return TuningConfig(
            name=str(raw["name"]),
            goal=str(raw["goal"]),
            trials=trials,
            time_limit=time_limit,
            sampler_seed=int(budget.get("sampler_seed", 0)),
            space=space,
            fixed=fixed,
            text=text,
        )
    except KeyError as error:
        raise ConfigError(f"{source}: missing {error}") from error


def override_budget(
    base: TuningConfig, trials: int | None = None, time_limit: float | None = None
) -> TuningConfig:
    """The study with another budget, which is what makes a walk-through quick.

    Only the number of trials and the time of a trial change. The search space, the roles and the fixed
    quantities are the scientific statement of a round and stay as the file has them; the text of the
    result is the text of the file with the two lines of `[budget]` replaced, comments kept.

    Raises:
        ConfigError: The budget cannot be used.
    """
    text = base.text
    for key, value in (("trials", trials), ("time_limit", time_limit)):
        if value is None:
            continue
        shown = str(int(value)) if key == "trials" else f"{float(value):g}"
        text, count = re.subn(rf"^{key}\s*=\s*[^#\n]*", f"{key} = {shown} ", text, flags=re.MULTILINE)
        if count == 0:
            text = text.replace("[budget]\n", f"[budget]\n{key} = {shown}\n", 1)
    return parse_tuning_config(text, base.name)


def _parameter(key: str, table: dict) -> Parameter:
    """A sampled quantity from its table of the file, checked."""
    if "." not in key:
        raise ConfigError(f"[space] {key!r} needs its table, e.g. 'training.{key}'")
    role, kind = table.get("role"), table.get("kind")
    if role not in ROLES:
        raise ConfigError(f"[space.{key}] role must be one of {ROLES}")
    if kind not in KINDS:
        raise ConfigError(f"[space.{key}] kind must be one of {KINDS}")
    if kind == "choice":
        values = tuple(table.get("values", ()))
        if not values:
            raise ConfigError(f"[space.{key}] choice needs values")
        return Parameter(key, role, kind, values=values)
    low, high = table.get("low"), table.get("high")
    if low is None or high is None or not low < high:
        raise ConfigError(f"[space.{key}] needs low < high")
    if kind == "log" and low <= 0:
        raise ConfigError(f"[space.{key}] a logarithmic range needs low > 0")
    if kind == "int" and not (isinstance(low, int) and isinstance(high, int)):
        raise ConfigError(f"[space.{key}] an integer range needs whole numbers")
    return Parameter(key, role, kind, low=low, high=high)


def sample(config: TuningConfig) -> list[dict[str, object]]:
    """The values of the sampled quantities in every trial, from a scrambled Sobol sequence.

    The sequence covers the space evenly, and the first trials are the same whatever the budget,
    so a study can be extended and a study with fewer trials is a prefix of one with more.
    """
    sobol = qmc.Sobol(len(config.space), scramble=True, seed=config.sampler_seed)
    points = sobol.random_base2(max(math.ceil(math.log2(config.trials)), 0))[: config.trials]
    return [
        {parameter.key: _value(parameter, float(u)) for parameter, u in zip(config.space, row, strict=True)}
        for row in points
    ]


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
