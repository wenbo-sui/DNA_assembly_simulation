import json
from pathlib import Path

import pytest

import core  # noqa: F401  启用 x64

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def phase1_config() -> dict:
    return json.loads((ROOT / "configs" / "phase1_membrane.json").read_text())
