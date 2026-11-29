from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
#: the models which are verified against roadrunner and run through the walk-through
MODELS_TOML = ROOT / "examples" / "models" / "models.toml"
#: small model of the documentation, the model of the tests without network
ABSORPTION = ROOT.parent / "docs" / "content" / "examples" / "absorption.xml"


@pytest.fixture
def absorption() -> Path:
    return ABSORPTION
