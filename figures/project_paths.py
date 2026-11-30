"""Paths shared by the figure notebooks."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FIGURES_DIR = REPO_ROOT / "figures" / "output"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
