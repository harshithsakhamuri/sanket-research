"""Fix-first prioritisation under limited officer capacity.

Each flagged project carries its recommended action set: the model-estimated
risk reduction ``gain = risk - new_risk`` and the effort of the plan.
*Fix-first* ranks by gain per unit effort; *risk-only* ranks by current risk.
Selection respects a project-count budget ``capacity`` and, optionally, a total
effort budget; neither is ever exceeded. Summed gain is the expected number of
model-estimated delays averted if the selected plans are carried out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRATEGIES = ("fix_first", "risk_only", "gain_only")


@dataclass
class Item:
    id: str
    risk: float
    new_risk: float
    effort: float
    valid: bool

    @property
    def gain(self) -> float:
        return max(0.0, self.risk - self.new_risk)


def order(items: list[Item], strategy: str) -> list[Item]:
    """Ranking of candidate projects for a strategy (stable, deterministic)."""
    if strategy == "fix_first":
        key = lambda it: (-(it.gain / it.effort) if it.effort > 0 else -np.inf, -it.risk, it.id)
    elif strategy == "risk_only":
        key = lambda it: (-it.risk, it.id)
    elif strategy == "gain_only":
        key = lambda it: (-it.gain, it.effort, it.id)
    else:
        raise ValueError(f"Unknown strategy '{strategy}'")
    return sorted([it for it in items if it.gain > 0], key=key)


def select(items: list[Item], capacity: int, effort_budget: float | None = None,
           strategy: str = "fix_first") -> dict:
    """Greedy selection in ranking order within count and effort budgets."""
    if capacity < 0:
        raise ValueError("capacity must be non-negative")
    if effort_budget is not None and effort_budget < 0:
        raise ValueError("effort_budget must be non-negative")
    chosen: list[Item] = []
    used = 0.0
    for it in order(items, strategy):
        if len(chosen) >= capacity:
            break
        if effort_budget is not None and used + it.effort > effort_budget + 1e-12:
            continue
        chosen.append(it)
        used += it.effort
    return {
        "strategy": strategy,
        "capacity": capacity,
        "effort_budget": effort_budget,
        "selected": [it.id for it in chosen],
        "n_selected": len(chosen),
        "expected_delays_averted": float(sum(it.gain for it in chosen)),
        "projects_below_threshold": int(sum(it.valid for it in chosen)),
        "effort_used": float(used),
    }


def curve(items: list[Item], strategy: str, max_n: int | None = None) -> list[dict]:
    """Cumulative model-estimated delays averted and effort as capacity grows 1..N."""
    ranked = order(items, strategy)
    n = len(ranked) if max_n is None else min(max_n, len(ranked))
    gains = np.cumsum([it.gain for it in ranked[:n]])
    effort = np.cumsum([it.effort for it in ranked[:n]])
    return [{"capacity": k + 1, "expected_delays_averted": float(gains[k]), "effort_used": float(effort[k])}
            for k in range(n)]
