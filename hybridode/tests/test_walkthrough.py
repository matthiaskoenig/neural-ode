"""The notebooks of `notebooks/` run and are committed without outputs.

The data, the network and a tiny budget of the tuning replace their assignments in the cell tagged
`parameters`; every other parameter keeps the value of the notebook. The generated files go to the
temporary `HYBRIDODE_RUNS` of the test; the apixaban model is downloaded once, as in `test_apixaban.py`.
"""

import json
import re
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from hybridode.data.studies import read_studies_config

from .conftest import CONFIGS, WALKTHROUGHS

NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
MECHANISTIC = NOTEBOOKS / "walkthrough_a_mechanistic.ipynb"
SIMPLE_NN = NOTEBOOKS / "walkthrough_b_simple_nn.ipynb"
SPLINE = NOTEBOOKS / "walkthrough_c_spline.ipynb"
NEURAL_ODE = NOTEBOOKS / "walkthrough_d_neural_ode.ipynb"
LATENT_ODE = NOTEBOOKS / "walkthrough_e_latent_ode.ipynb"
LOTKA_VOLTERRA = NOTEBOOKS / "walkthrough_lotka_volterra.ipynb"
DATALOADING = NOTEBOOKS / "walkthrough_dataloading.ipynb"
#: the study data of two of the notebooks; a local copy, not part of the repository
STUDIES = CONFIGS / "studies" / "apixaban.toml"


#: the budget of the tuning: a round (a file of `configs/tuning/`) with trials, seconds per trial, seeds and
#: (Adam, L-BFGS) steps, on a tiny scale
TUNING = {"TUNING": "'capacity'", "TRIALS": "2", "TIME_LIMIT": "900", "SEEDS": "2", "STEPS": "(60, 5)"}

#: seconds a cell may take. Generous, because the notebooks run in parallel with each other and
#: with the rest of the suite, and a cell which takes seconds alone can take minutes under that load.
CELL_TIMEOUT = 5400


def _run(notebook: Path, **values: object) -> None:
    """Runs a notebook with other values of the parameters in its cell tagged `parameters`.

    A value replaces the assignment of the same name in the cell, the other parameters keep what the
    notebook says, so a new parameter of a notebook needs no change here. A name which the cell does
    not assign is an error.
    """
    document = nbformat.read(notebook, as_version=4)
    [cell] = [cell for cell in document.cells if "parameters" in cell.metadata.get("tags", [])]
    source = cell.source
    for name, value in values.items():
        source, n = re.subn(
            rf"^{name} = .*$", lambda _, name=name, value=value: f"{name} = {value}", source, flags=re.M
        )
        assert n == 1, f"{notebook.name} has no parameter {name}"
    cell.source = source
    resources = {"metadata": {"path": str(notebook.parent)}}
    NotebookClient(document, timeout=CELL_TIMEOUT, resources=resources).execute()


@pytest.mark.parametrize(
    ("notebook", "data", "network"), WALKTHROUGHS, ids=lambda value: getattr(value, "stem", value)
)
def test_walkthrough_runs(notebook: Path, data: str, network: str) -> None:
    """B and C on both pairs, D and E on the small model: configuration to report on a tiny budget."""
    _run(notebook, DATA=repr(data), NETWORK=repr(network), **TUNING)


def test_dataloading_walkthrough_runs() -> None:
    """The study data, which only run where the local copy of the model repository is."""
    root = read_studies_config(STUDIES).root
    if not root.exists():
        pytest.skip(f"no local copy of the model repository at {root}")
    _run(DATALOADING, CASE="'apixaban'")


def test_mechanistic_walkthrough_runs() -> None:
    """The mechanistic baseline on the small model: fit of simulated patients and its evaluation.

    The fit of the 24 parameters of apixaban is the user's to run, as the study data are local.
    """
    _run(
        MECHANISTIC,
        DATA="'absorption'",
        SOURCE="'simulated'",
        SCAN_POINTS="5",
        PATIENTS="8",
        FIT_STARTS="2",
        FIT_ITERATIONS="30",
        PROFILE_POINTS="5",
        N_PATIENTS="2",
        OUT="''",
    )


def test_lotka_volterra_walkthrough_runs() -> None:
    """The mechanistic model, B, C, D and E with their tuning and evaluation, on a tiny budget."""
    _run(LOTKA_VOLTERRA, DATA="'lotka_volterra'", NETWORK="'mlp_32x2_nll'", **TUNING)


@pytest.mark.parametrize(
    "notebook",
    [MECHANISTIC, SIMPLE_NN, SPLINE, NEURAL_ODE, LATENT_ODE, LOTKA_VOLTERRA, DATALOADING],
    ids=lambda path: path.stem,
)
def test_notebook_has_no_outputs(notebook: Path) -> None:
    for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        assert not cell.get("outputs") and cell.get("execution_count") is None, cell["id"]
