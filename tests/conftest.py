import json
from pathlib import Path

import pytest

import core  # noqa: F401  启用 x64

ROOT = Path(__file__).resolve().parent.parent


def load_config(name: str) -> dict:
    return json.loads((ROOT / "configs" / name).read_text())


@pytest.fixture
def phase1_config() -> dict:
    return load_config("phase1_membrane.json")


@pytest.fixture
def population_config() -> dict:
    return load_config("phase1_population.json")
