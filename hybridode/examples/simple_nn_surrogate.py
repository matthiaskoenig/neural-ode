"""A run of the variant B, the SimpleNN: generates the panel, trains the network, diagnoses the run.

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
third argument, the figure of the fits of validation patients is drawn to that file; this is how
the figure of the documentation is regenerated.
"""

import json
import logging
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from hybridode.data.config import read_data_config
from hybridode.evaluation.plots import plot_fits, spread_subjects
from hybridode.setup.config import read_learning_config
from hybridode.setup.load import load
from hybridode.tuning.train import train

CONFIGS = Path(__file__).parents[1] / "configs"
DEFAULT_DATA = CONFIGS / "data" / "apixaban.toml"
DEFAULT_NETWORK = CONFIGS / "networks" / "mlp_64x3_nll.toml"


def main() -> None:
    """Trains the variant B, the SimpleNN, and prints the errors on the validation patients."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data = read_data_config(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA)
    learning = read_learning_config(Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_NETWORK)
    run = train(data, learning)
    metrics = json.loads((run / "metrics.json").read_text())
    print(
        f"\n{data.name}, {learning.name}: {metrics['train']['n_subjects']} training and"
        f" {metrics['valid']['n_subjects']} validation patients"
    )
    print(f"{'observable':<18}{'R2':>8}{'NRMSE':>8}{'prop.':>8}{'(data)':>8}")
    for name, values in metrics["valid"]["observables"].items():
        error = metrics["error_model"][name]
        print(
            f"{name:<18}{values['r2_truth']:>8.3f}{values['nrmse_truth']:>8.3f}"
            f"{error['proportional']:>8.3f}{error['proportional_data']:>8.3f}"
        )
    print(f"run: {run}")
    if len(sys.argv) > 3:
        _, _, panel, model = load(run)
        valid = panel.subset("valid")
        rows = spread_subjects(valid, 4)
        shown = np.linspace(panel.times[0], panel.times[-1], max(201, len(panel.times)))
        plot_fits(
            Path(sys.argv[3]),
            valid,
            rows,
            shown,
            np.asarray(model.network.predict(jnp.asarray(shown), jnp.asarray(valid.x[rows]))),
            f"{data.name}, {learning.name}, {model.network.output}: validation patients",
        )


if __name__ == "__main__":
    main()
