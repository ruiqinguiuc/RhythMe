"""Cross-validation folds by household: five folds, each holds out one home of every floorplan preset (10 homes)."""
import numpy as np
from common import paths_and_constants as C


def home_folds(seed=2026):
    """5 folds by household, stratified by floorplan preset (each fold holds out 1 home per preset)."""
    rng = np.random.default_rng(seed)
    fold = {}
    for p, hs in C.PRESET_HOMES.items():
        for f, h in zip(rng.permutation(5), hs):
            fold[h] = int(f)
    return fold
