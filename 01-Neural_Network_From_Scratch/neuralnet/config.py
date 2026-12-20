"""Project-wide settings: seed, paths and the shared random generator"""
from pathlib import Path

import numpy as np

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "mnist.npz"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"


def make_rng(seed=SEED):
    """One generator per run, used for the split, the initialization and the batch shuffling."""
    return np.random.default_rng(seed)
