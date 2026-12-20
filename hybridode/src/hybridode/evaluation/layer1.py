"""Layer 1 of the evaluation protocol, read from `configs/evaluation/layer1.toml`.

The measures which are fixed in advance, with the thresholds of the fold errors and of the coverage, the
floor below which a measurement enters no ratio, and the checks of the structure. One file serves every
variant, so a measure added to it is added for all of them; the walk-throughs print it and define nothing
of their own.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from hybridode.data.config import ConfigError

#: the file of the repository, next to `configs/data/` and `configs/networks/`
LAYER1_PATH = Path(__file__).resolve().parents[3] / "configs" / "evaluation" / "layer1.toml"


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
class Layer1:
    """The measures of layer 1 and their thresholds.

    Attributes:
        floor_factor: A measurement below this many times the additive noise enters no ratio.
        folds: The factors of the shares within a fold error.
        coverage_sd: The widths of the coverage, in standard deviations.
        measures: The columns of the table of layer 1.
        checks: The checks of the structure of a prediction.
        text: The text of the file.
    """

    floor_factor: float
    folds: tuple[float, ...]
    coverage_sd: tuple[float, ...]
    measures: tuple[Measure, ...]
    checks: tuple[Measure, ...]
    text: str


def read_layer1(path: Path | None = None) -> Layer1:
    """Reads and checks the file of layer 1; by default the one of the repository.

    Raises:
        ConfigError: The file does not exist, a table or key is missing or has a value which cannot be used,
            or a measure has a threshold which the file does not list.
    """
    path = LAYER1_PATH if path is None else Path(path)
    if not path.is_file():
        raise ConfigError(f"{path} does not exist: pass the file of layer 1 of configs/evaluation/")
    text = path.read_text()
    raw = tomllib.loads(text)
    try:
        layer = Layer1(
            floor_factor=float(raw["floor"]["factor"]),
            folds=tuple(float(value) for value in raw["folds"]["thresholds"]),
            coverage_sd=tuple(float(value) for value in raw["coverage"]["sd"]),
            measures=tuple(
                Measure(table["label"], table["key"], table.get("format", ".3f")) for table in raw["measures"]
            ),
            checks=tuple(Measure(table["label"], table["key"]) for table in raw["checks"]),
            text=text,
        )
    except KeyError as error:
        raise ConfigError(f"{path.name}: missing {error}") from error
    if (
        layer.floor_factor < 0
        or any(value <= 1 for value in layer.folds)
        or any(v <= 0 for v in layer.coverage_sd)
    ):
        raise ConfigError(
            f"{path.name}: the floor must not be negative, the folds above 1 and the widths positive"
        )
    keys = [measure.key for measure in layer.measures]
    if len(set(keys)) != len(keys):
        raise ConfigError(f"{path.name}: a measure is listed twice")
    known = {f"fold.within_{value:g}" for value in layer.folds} | {
        f"coverage_{value:g}sd" for value in layer.coverage_sd
    }
    for key in keys:
        if key.startswith(("fold.within_", "coverage_")) and key not in known:
            raise ConfigError(f"{path.name}: {key} needs its threshold in [folds] or [coverage]")
    return layer
