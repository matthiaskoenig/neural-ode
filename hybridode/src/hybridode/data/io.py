"""Saving and loading a panel as one `.npz` file."""

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hybridode.config import DataConfig
from hybridode.data.dataset import Panel, generate_panel
from hybridode.runs import dataset_path

logger = logging.getLogger(__name__)

_TUPLES = ("x_names", "y_names", "log_x")


def save_panel(path: Path, panel: Panel) -> None:
    """Writes the panel to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        np.savez_compressed(file, **{key: np.asarray(value) for key, value in asdict(panel).items()})


def load_panel(path: Path) -> Panel:
    """Reads a panel written by `save_panel`."""
    with np.load(path, allow_pickle=False) as file:
        fields = {key: file[key] for key in file.files}
    for key in _TUPLES:
        fields[key] = tuple(fields[key].tolist())
    return Panel(**fields)


def dataset(config: DataConfig, regenerate: bool = False) -> Panel:
    """The panel of the data: loaded from its file, or generated and saved if it does not exist."""
    path = dataset_path(config)
    if path.is_file() and not regenerate:
        logger.info("dataset %s", path)
        return load_panel(path)
    logger.info("generating %d patients", config.n_subjects)
    panel = generate_panel(config)
    save_panel(path, panel)
    logger.info("dataset written to %s", path)
    return panel
