"""Metadata of the translated example models."""

from pathlib import Path

from sbml2jax.model import JaxModel


def test_sbml_metadata() -> None:
    """Concentration units include the compartment volume."""
    examples = Path(__file__).resolve().parents[2] / "docs/content/examples"
    module = JaxModel.from_sbml(examples / "absorption.xml").module
    assert module.METADATA["C"] == ("Plasma concentration", "mg/litre")
    assert module.METADATA["Agut"][1] == "mg"
    assert module.TIME_UNIT == "minute"
