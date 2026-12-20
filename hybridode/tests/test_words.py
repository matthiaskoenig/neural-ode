"""The words of the thesis: Simulated Data and Study Data, nowhere the older names."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
#: the sources which are written by hand: the generated pages of the documentation are not
TEXT = (
    *ROOT.glob("src/**/*.py"),
    *ROOT.glob("configs/**/*.toml"),
    *ROOT.glob("notebooks/*.ipynb"),
    *ROOT.glob("*.md"),
    *(ROOT.parent / "docs" / "content" / "models").glob("[!w]*.md"),
)
OLD_WORDS = ("synth" + "etic", "virtual " + "patient")


def test_the_data_are_called_simulated_data_and_study_data() -> None:
    assert TEXT
    found = {
        f"{path.name}: {word}"
        for path in TEXT
        for word in OLD_WORDS
        if word in path.read_text(encoding="utf-8").lower()
    }
    assert not found


def test_the_source_of_a_notebook_is_simulated_or_study() -> None:
    values = {
        match
        for path in ROOT.glob("notebooks/walkthrough_*.ipynb")
        for match in re.findall(r'SOURCE\s*=+\s*\\"(\w+)\\"', path.read_text(encoding="utf-8"))
    }
    assert values and values <= {"simulated", "study"}
