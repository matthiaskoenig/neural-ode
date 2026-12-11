"""The trained model of a run, from the files of its directory."""

import json
from pathlib import Path

from mlcore.checkpoint import load_weights

from hybridode.config import DataConfig, LearningConfig, read_data_config, read_learning_config
from hybridode.data.dataset import Panel
from hybridode.data.io import load_panel
from hybridode.runs import runs_dir
from hybridode.variants.simple_nn_surrogate import SimpleNNSurrogate, build


def load(directory: Path) -> tuple[DataConfig, LearningConfig, Panel, SimpleNNSurrogate]:
    """The data and the learning configuration, the panel and the trained model of a run."""
    data = read_data_config(directory / "data.toml")
    learning = read_learning_config(directory / "network.toml")
    record = json.loads((directory / "run.json").read_text())
    panel = load_panel(runs_dir() / record["dataset"])
    # runs of earlier versions have no entry and are pointwise
    model = build(data, learning, panel, record.get("output", "pointwise"))
    return data, learning, panel, load_weights(directory / "weights.eqx", model)
