"""The walk-through notebooks run and are committed without outputs.

`walkthrough.ipynb` runs for every model of `models.toml` and two cases of the
SBML test suite, `walkthrough_testsuite.ipynb` for two cases, with its results
and report in a temporary directory. The settings are set by replacing the
cell tagged `parameters`. The published models and the suite are downloaded
once, as in `test_models.py`.
"""

import json
import shutil
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from sbml2jax.pinned import read_pinned

from .conftest import MODELS_TOML

NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
NOTEBOOK = NOTEBOOKS / "walkthrough.ipynb"
#: cases of the SBML test suite which pass: reactions only, and a hierarchical (comp) model
TESTSUITE_CASES = ["00001", "01124"]


def run(path: Path, parameters: str) -> None:
    """Execute the notebook `path` with the source of its cell tagged `parameters` replaced."""
    notebook = nbformat.read(path, as_version=4)
    [cell] = [cell for cell in notebook.cells if "parameters" in cell.metadata.get("tags", [])]
    cell.source = parameters
    NotebookClient(notebook, timeout=900, resources={"metadata": {"path": str(path.parent)}}).execute()


@pytest.mark.parametrize("model", [*read_pinned(MODELS_TOML), *TESTSUITE_CASES])
def test_walkthrough_runs(model: str) -> None:
    run(NOTEBOOK, f"MODEL = {model!r}")


def test_testsuite_walkthrough_runs(tmp_path: Path) -> None:
    """Two cases, merged into a copy of the committed results; the report is written."""
    results = tmp_path / "results.json"
    shutil.copy(NOTEBOOKS.parent / "testsuite" / "results.json", results)
    report = tmp_path / "testsuite.md"
    parameters = [
        f"CASES = {TESTSUITE_CASES!r}",
        "PROCESSES = 2",
        f"RESULTS = {str(results)!r}",
        f"REPORT = {str(report)!r}",
    ]
    run(NOTEBOOKS / "walkthrough_testsuite.ipynb", "\n".join(parameters))
    assert len(json.loads(results.read_text())) == 1823
    assert report.read_text(encoding="utf-8").startswith("# SBML test suite")


@pytest.mark.parametrize("path", sorted(NOTEBOOKS.glob("*.ipynb")), ids=lambda p: p.name)
def test_notebooks_have_no_outputs(path: Path) -> None:
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        assert not cell.get("outputs") and cell.get("execution_count") is None, cell["id"]
