"""Shared helpers. Tests that need licensed data skip when the files are not there."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "_data"
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def data():
    """Path of a file in _data. The test is skipped if the file has not been built."""

    def path(name):
        file = DATA_DIR / name
        if not file.exists():
            pytest.skip(f"needs _data/{name}: run `uv run doit` first")
        return file

    return path
