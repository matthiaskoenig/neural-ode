"""A run of the SimpleNN-Surrogate: generates the panel, trains the network, evaluates the run.

    # the apixaban data with configs/networks/mlp_64x3_nll.toml
    uv run python examples/simple_nn_surrogate.py
    # another case
    uv run python examples/simple_nn_surrogate.py \
        configs/data/absorption.toml configs/networks/mlp_32x2_nll.toml
    # with the figure of the documentation
    uv run python examples/simple_nn_surrogate.py \
        configs/data/apixaban.toml configs/networks/mlp_64x3_nll.toml \
        ../docs/content/images/simple-nn-surrogate-fits.png

The run is written below `HYBRIDODE_RUNS` (default `~/.cache/hybridode/runs`). With a
third argument, the figure of the fits is copied to that file; this is how
the figure of the documentation is regenerated.
"""

import json
import logging
import shutil
import sys
from pathlib import Path

from hybridode.config import read_data_config, read_learning_config
from hybridode.training.train import train

CONFIGS = Path(__file__).parents[1] / "configs"
DEFAULT_DATA = CONFIGS / "data" / "apixaban.toml"
DEFAULT_NETWORK = CONFIGS / "networks" / "mlp_64x3_nll.toml"


def main() -> None:
    """Trains the SimpleNN-Surrogate and prints the errors on the validation patients."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data = read_data_config(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA)
    learning = read_learning_config(Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_NETWORK)
    run = train(data, learning)
    metrics = json.loads((run / "metrics.json").read_text())
    print(
        f"\n{data.name}, {learning.name}: {metrics['n_train']} training and"
        f" {metrics['n_valid']} validation patients"
    )
    print(f"{'observable':<18}{'R2':>8}{'NRMSE':>8}{'prop.':>8}{'(data)':>8}")
    for name, values in metrics["observables"]["valid"].items():
        error = metrics["error_model"][name]
        print(
            f"{name:<18}{values['r2_truth']:>8.3f}{values['nrmse_truth']:>8.3f}"
            f"{error['proportional']:>8.3f}{error['proportional_data']:>8.3f}"
        )
    print(f"run: {run}")
    if len(sys.argv) > 3:
        shutil.copyfile(run / "fits.png", sys.argv[3])


if __name__ == "__main__":
    main()
