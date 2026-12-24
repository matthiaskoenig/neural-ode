"""Saving and loading synthetic data as one `.npz` file, and where the files of the datasets go.

All generated files (datasets, and the weights, logs and figures of the runs) are written
below one directory, `HYBRIDODE_RUNS` or `~/.cache/hybridode/runs`. In Colab the variable
points to a folder of Google Drive.
"""

import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hybridode.data.config import DataConfig
from hybridode.data.dataset import N_REFERENCE, SyntheticData, generate_data, population_scale

logger = logging.getLogger(__name__)

#: environment variable with the directory of the generated files
RUNS_ENV = "HYBRIDODE_RUNS"

_TUPLES = ("x_names", "y_names", "log_x", "u0_names")


def runs_dir() -> Path:
    """Root of the generated files, `HYBRIDODE_RUNS` or `~/.cache/hybridode/runs`."""
    return Path(os.environ.get(RUNS_ENV, Path.home() / ".cache" / "hybridode" / "runs"))


def dataset_path(config: DataConfig) -> Path:
    """File of the dataset of the data; a change of the data settings gives another file."""
    return runs_dir() / "datasets" / f"{config.name}-{config.data_hash()}" / "dataset.npz"


def save_data(path: Path, synthetic: SyntheticData) -> None:
    """Writes the synthetic data to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        np.savez_compressed(file, **{key: np.asarray(value) for key, value in asdict(synthetic).items()})


def load_data(path: Path) -> SyntheticData:
    """Reads synthetic data written by `save_data`."""
    with np.load(path, allow_pickle=False) as file:
        fields = {key: file[key] for key in file.files}
    for key in _TUPLES:
        fields[key] = tuple(fields[key].tolist())
    fields["n_initial"] = int(fields["n_initial"])
    return SyntheticData(**fields)


def dataset(config: DataConfig, regenerate: bool = False) -> SyntheticData:
    """The synthetic data: loaded from their file, or generated and saved if it does not exist."""
    path = dataset_path(config)
    if path.is_file() and not regenerate:
        logger.info("dataset %s", path)
        return load_data(path)
    logger.info("generating %d patients", config.n_subjects)
    synthetic = generate_data(config)
    save_data(path, synthetic)
    logger.info("dataset written to %s", path)
    return synthetic


def reference_scale(config: DataConfig) -> np.ndarray:
    """The spread of the population per observable (`dataset.population_scale`), simulated once and kept.

    The file lies next to the dataset of the data and is made again if the size of the sample changed.
    """
    path = dataset_path(config).with_name("population_scale.json")
    if path.is_file():
        stored = json.loads(path.read_text())
        if stored["n_reference"] == N_REFERENCE:
            return np.asarray(stored["scale"])
    logger.info("simulating %d patients for the spread of the population", N_REFERENCE)
    scale = population_scale(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"n_reference": N_REFERENCE, "observables": list(config.measured_names), "scale": scale.tolist()}
        )
        + "\n"
    )
    return scale
