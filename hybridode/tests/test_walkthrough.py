"""The notebooks of `notebooks/` run and are committed without outputs.

The data, the network, the output form or variant and a tiny budget of the tuning replace the cell
tagged `parameters`. The generated files go to the temporary `HYBRIDODE_RUNS` of the test; the
apixaban model is downloaded once, as in `test_apixaban.py`.
"""

import json
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from hybridode.data.studies import read_studies_config

from .conftest import CONFIGS, PAIRS, WALKTHROUGHS

NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
NOTEBOOK = NOTEBOOKS / "walkthrough_simple_nn_surrogate.ipynb"
NEURAL_ODE = NOTEBOOKS / "walkthrough_neural_ode_surrogate.ipynb"
LATENT_ODE = NOTEBOOKS / "walkthrough_latent_ode_surrogate.ipynb"
DATALOADING = NOTEBOOKS / "walkthrough_dataloading.ipynb"
MECHANISTIC = NOTEBOOKS / "walkthrough_mechanistic_ode.ipynb"
LOTKA_VOLTERRA = NOTEBOOKS / "walkthrough_lotka_volterra.ipynb"
#: the study data of two of the notebooks; a local copy, not part of the repository
STUDIES = CONFIGS / "studies" / "apixaban.toml"


#: the round of the tuning, a file of `configs/tuning/`, on a tiny budget: trials, seconds per trial,
#: seeds, (Adam, L-BFGS) steps
TUNING = "TUNING = 'capacity'\nTRIALS = 2\nTIME_LIMIT = 900\nSEEDS = 2\nSTEPS = (60, 5)"

#: seconds a cell may take. Generous, because the notebooks run in parallel with each other and
#: with the rest of the suite, and a cell which takes seconds alone can take minutes under that load.
CELL_TIMEOUT = 5400


def _run(notebook: Path, parameters: str) -> None:
    """Runs a notebook with other values in its cell tagged `parameters`."""
    document = nbformat.read(notebook, as_version=4)
    [cell] = [cell for cell in document.cells if "parameters" in cell.metadata.get("tags", [])]
    cell.source = parameters
    resources = {"metadata": {"path": str(notebook.parent)}}
    NotebookClient(document, timeout=CELL_TIMEOUT, resources=resources).execute()


@pytest.mark.parametrize(("data", "network", "output"), WALKTHROUGHS)
def test_walkthrough_runs(data: str, network: str, output: str) -> None:
    _run(NOTEBOOK, f"DATA = {data!r}\nNETWORK = {network!r}\nOUTPUT = {output!r}\n{TUNING}")


def test_neural_ode_walkthrough_runs() -> None:
    """The NeuralODE-Surrogate on the small model; every training step solves an ODE per patient."""
    data, network = PAIRS[0]
    _run(NEURAL_ODE, f"DATA = {data!r}\nNETWORK = {network!r}\nVARIANT = 'neural_ode'\n{TUNING}")


def test_latent_ode_walkthrough_runs() -> None:
    """The LatentODE-Surrogate on the small model: encoder, an ODE on the hidden state, decoder."""
    data, network = PAIRS[0]
    _run(LATENT_ODE, f"DATA = {data!r}\nNETWORK = {network!r}\nVARIANT = 'latent_ode'\n{TUNING}")


def test_dataloading_walkthrough_runs() -> None:
    """The study data, which only run where the local copy of the model repository is."""
    root = read_studies_config(STUDIES).root
    if not root.exists():
        pytest.skip(f"no local copy of the model repository at {root}")
    _run(DATALOADING, "CASE = 'apixaban'")


def test_mechanistic_walkthrough_runs() -> None:
    """The mechanistic baseline on the small model: fit of simulated patients and its evaluation.

    The fit of the 24 parameters of apixaban is the user's to run, as the study data are local.
    """
    _run(
        MECHANISTIC,
        "DATA = 'absorption'\nSOURCE = 'simulated'\nSCAN_POINTS = 5\nSCAN_DOSE_FACTOR = 2.5\nPATIENTS = 8\n"
        "FIT_STARTS = 2\nFIT_ITERATIONS = 30\nPROFILE_POINTS = 5\nN_PATIENTS = 2\n"
        "VALIDATION_RATIO = 2.0\nCOMPARE_STRATEGIES = True\nSTUDY_SPLIT = 'published'\nOUT = ''",
    )


def test_lotka_volterra_walkthrough_runs() -> None:
    """The mechanistic model, B1 and B2 with their tuning and evaluation, on a tiny budget."""
    _run(LOTKA_VOLTERRA, f"DATA = 'lotka_volterra'\nNETWORK = 'mlp_32x2_nll'\n{TUNING}")


@pytest.mark.parametrize(
    "notebook",
    [NOTEBOOK, NEURAL_ODE, LATENT_ODE, DATALOADING, MECHANISTIC, LOTKA_VOLTERRA],
    ids=lambda path: path.stem,
)
def test_notebook_has_no_outputs(notebook: Path) -> None:
    for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        assert not cell.get("outputs") and cell.get("execution_count") is None, cell["id"]
