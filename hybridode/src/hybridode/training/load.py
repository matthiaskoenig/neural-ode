"""The trained model of a run, from the files of its directory."""

import json
from pathlib import Path

from hybridode.config import DataConfig, LearningConfig, read_data_config, read_learning_config
from hybridode.data.dataset import Panel
from hybridode.data.io import load_panel
from hybridode.mlcore.checkpoint import load_weights
from hybridode.runs import runs_dir
from hybridode.variants import build
from hybridode.variants.neural_ode_surrogate import NeuralODESurrogate
from hybridode.variants.simple_nn_surrogate import SimpleNNSurrogate


def load(
    directory: Path,
) -> tuple[DataConfig, LearningConfig, Panel, SimpleNNSurrogate | NeuralODESurrogate]:
    """The data and the learning configuration, the panel and the trained model of a run."""
    data = read_data_config(directory / "data.toml")
    learning = read_learning_config(directory / "network.toml")
    record = json.loads((directory / "run.json").read_text())
    panel = load_panel(runs_dir() / record["dataset"])
    # runs of earlier versions have no variant and no output form: they are the pointwise SimpleNN-Surrogate
    variant, output = record.get("variant", "simple_nn"), record.get("output", "pointwise")
    model = build(data, learning, panel, variant, output)
    return data, learning, panel, load_weights(directory / "weights.eqx", model)
