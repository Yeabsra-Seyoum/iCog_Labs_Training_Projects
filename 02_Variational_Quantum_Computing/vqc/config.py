"""Seed, paths and training settings shared by every experiment."""
from pathlib import Path

import numpy as np

SEED = 7                                                  # same seed as the workshop experiment
ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"

N_PAIRS = 64                                              # 64 directions + 64 mirror images = 128 training points
N_TEST = 1024                                             # held-out test directions
LR = 1.0                                                  # gradient-descent learning rate
STEPS = 20                                                # number of full-batch updates


def make_rng(seed=SEED):
    """Return a seeded random generator so every run is reproducible."""
    return np.random.default_rng(seed)
