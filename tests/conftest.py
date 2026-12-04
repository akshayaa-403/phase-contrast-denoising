import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def results_dir() -> Path:
    """The committed results of the Colab run (override with CARDIOMOTION_RESULTS)."""
    return ROOT / os.environ.get("CARDIOMOTION_RESULTS", "results")


@pytest.fixture(scope="session")
def notebook_path() -> Path:
    return ROOT / "notebooks" / "cardiomotion.ipynb"
