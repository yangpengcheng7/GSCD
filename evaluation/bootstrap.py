"""Frozen descriptive patient bootstrap."""

from __future__ import annotations

import numpy as np


BOOTSTRAP_SEED = 20260815
N_BOOTSTRAP = 10_000


def bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOTSTRAP,
) -> tuple[float, float]:
    """Return the 2.5/97.5 percentile interval for a patient-level mean."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("bootstrap requires at least one patient value")
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def manuscript_rng() -> np.random.Generator:
    """Create the RNG used by the confirmatory aggregation script."""
    return np.random.default_rng(BOOTSTRAP_SEED)
