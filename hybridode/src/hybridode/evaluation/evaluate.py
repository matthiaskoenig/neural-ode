"""The final evaluation of a run: its quality on the test patients, which no decision has used."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hybridode.data.dataset import TEST
from hybridode.evaluation.plots import MANY_TIMES, plot_fits, plot_parity, spread_subjects
from hybridode.setup.load import load
from hybridode.shared.metrics import panel_metrics


def evaluate(directory: Path) -> dict:
    """Evaluates a trained run on the test patients, from its saved weights.

    Adds `test` to `metrics.json` and writes `test_fits.png` and `test_parity.png`. Run it
    once the model and its setting are chosen: the test patients are for no decision.

    Returns:
        The errors per observable on the test patients, with the part of the split and the
        number of patients they were computed on.
    """
    data, learning, panel, model = load(directory)
    predict = jax.jit(lambda times, x: model.network.predict(times, x))
    times = jnp.asarray(panel.times)
    test = panel.subset(TEST)
    metrics = panel_metrics(np.asarray(predict(times, jnp.asarray(test.x))), test)
    path = directory / "metrics.json"
    record = json.loads(path.read_text()) if path.is_file() else {}
    record[TEST] = metrics
    path.write_text(json.dumps(record, indent=2) + "\n")

    rows = spread_subjects(test, 4)
    # the grid form has no values between its times: it is drawn on them, with markers if they are few
    on_grid = model.network.output == "grid"
    n_shown = max(201, len(panel.times))
    shown = panel.times if on_grid else np.linspace(panel.times[0], panel.times[-1], n_shown)
    title = f"{data.name}, {learning.name}, {model.network.output}: test patients"
    plot_fits(
        directory / "test_fits.png",
        test,
        rows,
        shown,
        np.asarray(predict(jnp.asarray(shown), jnp.asarray(test.x[rows]))),
        title,
        markers=on_grid and len(panel.times) <= MANY_TIMES,
    )
    plot_parity(
        directory / "test_parity.png",
        test,
        np.asarray(predict(times, jnp.asarray(test.x))),
        f"{title}, all sampling times",
    )
    return metrics
