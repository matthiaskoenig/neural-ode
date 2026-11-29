"""The walk-through notebook runs for every case of `configs/` and is committed without outputs.

The case is set by replacing the cell tagged `parameters`. The generated files
go to the temporary `HYBRID_RUNS` of the test; the apixaban model is
downloaded once, as in `test_apixaban.py`.
"""

import json
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from .conftest import CONFIGS

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "walkthrough_warmup.ipynb"


@pytest.mark.parametrize("case", sorted(path.stem for path in CONFIGS.glob("*.toml")))
def test_walkthrough_runs(case: str) -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    [cell] = [cell for cell in notebook.cells if "parameters" in cell.metadata.get("tags", [])]
    cell.source = f"CASE = {case!r}"
    NotebookClient(notebook, timeout=1800, resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()


def test_walkthrough_has_no_outputs() -> None:
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        assert not cell.get("outputs") and cell.get("execution_count") is None, cell["id"]
