"""Shared helpers. Tests that need licensed data skip when the files are not there."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def data():
    """Path of a data or output file. The test is skipped if it has not been built."""

    def path(name, folder="_data"):
        file = ROOT / folder / name
        if not file.exists():
            pytest.skip(f"needs {folder}/{name}: run `uv run doit` first")
        return file

    return path
