"""Discretisation of per-step search signals into state features."""

import numpy as np

from .config import (
    MAX_ZERO_NOVELTY_RUN,
    NOVELTY_THRESHOLD,
    REPEATED_DIVERSITY_EPS,
    STEP_EDGES,
)


def step_bin_of(step):
    """Discretize the search step (scalar or array)."""
    return np.searchsorted(STEP_EDGES, step, side="right") - 1


def next_zero_novelty_run(previous_run, novelty):
    """Count consecutive zero-novelty steps, capped."""
    if novelty > 0:
        return 0
    return min(MAX_ZERO_NOVELTY_RUN, previous_run + 1)


def novelty_bin_of(novelty):
    """0 = none, 1 = low, 2 = high (scalar or array)."""
    return np.where(
        novelty == 0,
        0,
        np.where(novelty < NOVELTY_THRESHOLD, 1, 2)
    )


def is_repeated_diversity(diversity):
    return np.abs(diversity) < REPEATED_DIVERSITY_EPS
