"""The model of a run of any variant, from the files of its directory."""

import json
from pathlib import Path

from hybridode.data.config import DataConfig, read_data_config
from hybridode.data.dataset import SyntheticData
from hybridode.data.io import load_data, runs_dir
from hybridode.setup.config import LearningConfig, read_learning_config
from hybridode.setup.io.checkpoint import load_weights
from hybridode.setup.variants import TrainedModel, build
from hybridode.setup.variants.a_mechanistic import locate_model


def load(directory: Path) -> tuple[DataConfig, LearningConfig | None, SyntheticData, TrainedModel]:
    """The data and the learning configuration, the synthetic data and the trained model of a run.

    A run of variant A has no network file, so its learning configuration is `None`.
    """
    record = json.loads((directory / "run.json").read_text())
    data = locate_model(read_data_config(directory / "data.toml"), record)
    learning = None if record["network"] is None else read_learning_config(directory / "network.toml")
    synthetic = load_data(runs_dir() / record["dataset"])
    model = build(data, learning, synthetic, record["variant"])
    return data, learning, synthetic, load_weights(directory / "weights.eqx", model)
