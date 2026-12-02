"""Cost-sensitive thresholds, validation-tuned risk tiers and decision curves."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import config as C
from .metrics import net_benefit, net_benefit_all

THRESHOLD_GRID = np.round(np.arange(0.01, 0.991, 0.005), 3)
COST_RATIO_GRID = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0]


def expected_cost(y: np.ndarray, p: np.ndarray, t: float, cost_ratio: float) -> float:
    """Mean cost per project: false alarm = 1, missed delay = ``cost_ratio``."""
    pred = np.asarray(p) >= t
    y = np.asarray(y)
    fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1))
    return float((fp + cost_ratio * fn) / len(y))


def cost_threshold(y_val: np.ndarray, p_val: np.ndarray, cost_ratio: float) -> dict:
    """Threshold minimising expected cost on the validation split.

    Ties are broken towards the Bayes threshold ``1 / (1 + cost_ratio)`` that a
    perfectly calibrated model would use.
    """
    if cost_ratio <= 0:
        raise ValueError("cost_ratio must be positive")
    bayes = 1.0 / (1.0 + cost_ratio)
    costs = np.array([expected_cost(y_val, p_val, t, cost_ratio) for t in THRESHOLD_GRID])
    best = costs.min()
    candidates = THRESHOLD_GRID[np.isclose(costs, best)]
    t = float(candidates[np.argmin(np.abs(candidates - bayes))])
    return {"cost_ratio": float(cost_ratio), "threshold": t, "bayes_threshold": bayes,
            "validation_expected_cost": float(best)}


@dataclass
class Tiers:
    """Tier cut-points tuned on validation: Low < low <= Medium < t <= High < critical <= Critical."""

    low: float
    critical: float
    low_max_rate: float
    critical_min_rate: float

    def tier(self, p: float, threshold: float) -> str:
        mid = min(max(threshold, self.low), self.critical)
        if p >= self.critical:
            return "Critical"
        if p >= mid:
            return "High"
        if p >= self.low:
            return "Medium"
        return "Low"

    def to_dict(self) -> dict:
        return asdict(self)


def tune_tiers(
    y_val: np.ndarray,
    p_val: np.ndarray,
    low_max_rate: float = C.TIER_LOW_MAX_RATE,
    critical_min_rate: float = C.TIER_CRITICAL_MIN_RATE,
    min_count: int = C.TIER_MIN_COUNT,
) -> Tiers:
    """Largest ``low`` with observed delay rate <= target below it, and smallest
    ``critical`` with observed rate >= target above it (each with >= min_count projects)."""
    y = np.asarray(y_val)
    p = np.asarray(p_val)
    low = None
    for t in THRESHOLD_GRID:
        m = p < t
        if m.sum() >= min_count and y[m].mean() <= low_max_rate:
            low = float(t)
    crit = None
    for t in THRESHOLD_GRID[::-1]:
        m = p >= t
        if m.sum() >= min_count and y[m].mean() >= critical_min_rate:
            crit = float(t)
    if low is None or crit is None or low >= crit:
        raise ValueError(
            f"Cannot tune tiers on validation (low={low}, critical={crit}); "
            "the model does not reach the target purity"
        )
    return Tiers(low=low, critical=crit, low_max_rate=low_max_rate, critical_min_rate=critical_min_rate)


def decision_curve(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray | None = None) -> list[dict]:
    """Net benefit of the model vs treat-all / treat-none across threshold probabilities."""
    ts = thresholds if thresholds is not None else np.round(np.arange(0.05, 0.951, 0.01), 3)
    return [
        {"threshold": float(t), "cost_ratio_equivalent": float((1 - t) / t),
         "net_benefit_model": net_benefit(y, p, t), "net_benefit_all": net_benefit_all(y, t),
         "net_benefit_none": 0.0}
        for t in ts
    ]
