"""Data files of the repository."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def load(name):
    """Data that the notebooks generate with fixed random seeds, written by oracle/run_notebooks.py."""
    return json.loads((DATA / f"{name}.json").read_text())
