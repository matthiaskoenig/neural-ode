"""The walk-through notebook runs for the data and networks of `configs/` and is committed without outputs.

The data, the network and the output form replace the cell tagged `parameters`. The generated files
go to the temporary `HYBRIDODE_RUNS` of the test; the apixaban model is
downloaded once, as in `test_apixaban.py`.
"""

import json
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from .conftest import WALKTHROUGHS

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "walkthrough_simple_nn_surrogate.ipynb"


@pytest.mark.parametrize(("data", "network", "output"), WALKTHROUGHS)
def test_walkthrough_runs(data: str, network: str, output: str) -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    [cell] = [cell for cell in notebook.cells if "parameters" in cell.metadata.get("tags", [])]
    cell.source = f"DATA = {data!r}\nNETWORK = {network!r}\nOUTPUT = {output!r}"
    NotebookClient(notebook, timeout=1800, resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()


def test_walkthrough_has_no_outputs() -> None:
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        assert not cell.get("outputs") and cell.get("execution_count") is None, cell["id"]
