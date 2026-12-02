"""Percentile bootstrap over evaluated projects (fixed seed, 1,000 resamples)."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from bhoomiguard import config as C

N_RESAMPLES = 1000
LEVEL = 0.95


def resample_indices(n: int, b: int = N_RESAMPLES, seed: int = C.SEED) -> np.ndarray:
    """(b, n) matrix of with-replacement project indices; same seed -> same resamples."""
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def interval(estimate: float, samples: np.ndarray) -> dict:
    """Point estimate (on the original sample) with percentile 95% CI and bootstrap s.e."""
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    a = (1 - LEVEL) / 2
    if len(s) == 0:
        return {"estimate": float(estimate), "ci_low": None, "ci_high": None, "se": None, "n_resamples": 0}
    return {"estimate": float(estimate), "ci_low": float(np.quantile(s, a)), "ci_high": float(np.quantile(s, 1 - a)),
            "se": float(s.std(ddof=1)) if len(s) > 1 else 0.0, "n_resamples": int(len(s))}


def bootstrap(stat: Callable[[np.ndarray], float], n: int, b: int = N_RESAMPLES, seed: int = C.SEED,
              idx: np.ndarray | None = None) -> dict:
    """CI of ``stat(indices)`` where ``stat`` maps an index array to a number."""
    idx = resample_indices(n, b, seed) if idx is None else idx
    return interval(stat(np.arange(n)), np.array([stat(r) for r in idx]))
