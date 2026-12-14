"""Experiments-to-find from search traces and TRAIN-window moments only (no holdout)."""
from __future__ import annotations

import numpy as np

BUDGET = 100
DISCOVERY = 0.9


def current_picks(seq: np.ndarray, sharpe: np.ndarray) -> np.ndarray:
    """The best config (in sample) seen so far, at every step."""
    seen = sharpe[seq]
    best_step = np.maximum.accumulate(
        np.where(seen >= np.maximum.accumulate(seen), np.arange(len(seq)), 0))
    return seq[best_step]


def qualifying(gain: np.ndarray) -> np.ndarray:
    """Configs with at least 90% of the largest true gain in the grid."""
    return gain >= DISCOVERY * gain.max()


def found_by_step(seq: np.ndarray, sharpe: np.ndarray, gain: np.ndarray) -> np.ndarray:
    return qualifying(gain)[current_picks(seq, sharpe)]


def steps_to_discovery(found: np.ndarray) -> int:
    """1-based; a run that never finds it counts as BUDGET."""
    return min(int(np.argmax(found)) + 1, BUDGET) if found.any() else BUDGET
