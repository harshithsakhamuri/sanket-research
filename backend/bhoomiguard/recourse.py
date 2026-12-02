"""Constraint-aware recourse: the smallest-effort feasible action set that brings
the model-estimated delay risk below the decision threshold.

Constraints
-----------
* Only the 7 actionable features change, each only in its feasible direction
  (backlogs shrink towards 0, acquired parcels grow towards total parcels,
  survey completion grows towards 100 %).
* Immutable fields (district, stage, total parcels, landowners, previous
  delay) are never touched.
* Derived fields (pending parcels, land-pending %) are recomputed from the
  parcel counts for every candidate.

Search
------
1. Grid search over backlog fractions: each actionable feature moves by a
   fraction in ``levels`` of its feasible range (all combinations).
2. The cheapest valid candidate (MAD-scaled, optionally weighted L1 effort)
   is refined by greedy tightening: repeatedly evaluate, for each changed
   feature, every smaller change on a fine grid and apply the single
   largest effort reduction that stays valid.

Validity means ``risk < threshold - margin`` under the model. All outputs are
*model-estimated*; nothing here guarantees that a real delay is prevented.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import config as C

ACTION_FEATURES: list[str] = list(C.ACTIONABLE)
DIRECTIONS = np.array([C.ACTIONABLE[f] for f in ACTION_FEATURES], dtype=float)
_IS_INT = np.array([f in C.INTEGER_COLUMNS for f in ACTION_FEATURES])
_SURVEY = ACTION_FEATURES.index("survey_completed_percent")
_ACQ = ACTION_FEATURES.index("acquired_land_parcels")

PredictFn = Callable[[pd.DataFrame], np.ndarray]


@dataclass
class RecourseConfig:
    """Search settings. ``weights`` scale each feature's MAD-normalised effort."""

    levels: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    margin: float = 0.0
    weights: dict[str, float] | None = None
    fine_steps: int = 50
    max_tighten_steps: int = 30


@dataclass
class Action:
    feature: str
    label: str
    current: float
    proposed: float
    change: float
    direction: str
    effort: float


@dataclass
class RecourseResult:
    status: str  # "not_flagged" | "found" | "infeasible"
    valid: bool
    original_risk: float
    new_risk: float
    threshold: float
    target: float
    effort: float
    n_changed: int
    actions: list[Action] = field(default_factory=list)
    counterfactual: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["risk_reduction"] = self.original_risk - self.new_risk
        return d


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


class RecourseEngine:
    """Search engine bound to a probability function and MAD effort scales."""

    def __init__(self, predict_fn: PredictFn, mad: dict[str, float], config: RecourseConfig | None = None):
        missing = [f for f in ACTION_FEATURES if f not in mad]
        if missing:
            raise ValueError(f"MAD missing for actionable features {missing}")
        self.predict_fn = predict_fn
        self.config = config or RecourseConfig()
        self.mad = np.array([float(mad[f]) for f in ACTION_FEATURES])
        if (self.mad <= 0).any():
            raise ValueError("MAD must be positive for every actionable feature")

    # ----------------------------------------------------------------- helpers
    def weights(self, override: dict[str, float] | None = None) -> np.ndarray:
        w = dict.fromkeys(ACTION_FEATURES, 1.0)
        w.update(self.config.weights or {})
        w.update(override or {})
        return np.array([float(w[f]) for f in ACTION_FEATURES])

    @staticmethod
    def feasible_range(x: dict) -> np.ndarray:
        """Largest allowed absolute change of each actionable feature."""
        rng = np.zeros(len(ACTION_FEATURES))
        for j, f in enumerate(ACTION_FEATURES):
            if f == "acquired_land_parcels":
                rng[j] = max(0, int(x["total_land_parcels"]) - int(x["acquired_land_parcels"]))
            elif f == "survey_completed_percent":
                rng[j] = max(0.0, round(C.SURVEY_MAX - float(x[f]), 1))
            else:
                rng[j] = max(0, int(x[f]))
        return rng

    @staticmethod
    def round_deltas(d: np.ndarray, rng: np.ndarray) -> np.ndarray:
        """Integers for count features, one decimal for survey, clipped to the range."""
        out = np.where(_IS_INT, np.round(d), np.round(d, 1))
        return np.clip(out, 0, rng)

    @staticmethod
    def build(x: dict, deltas: np.ndarray) -> pd.DataFrame:
        """Candidate projects: x moved by ``deltas`` (m x 7) with derived fields recomputed."""
        m = deltas.shape[0]
        cols: dict[str, np.ndarray] = {}
        for f in C.FEATURES:
            cols[f] = np.repeat(np.array([x[f]], dtype=object if f in C.CATEGORICAL else float), m)
        for j, f in enumerate(ACTION_FEATURES):
            cols[f] = float(x[f]) + DIRECTIONS[j] * deltas[:, j]
        cols["survey_completed_percent"] = np.round(cols["survey_completed_percent"], 1)
        total = cols["total_land_parcels"]
        pending = np.clip(total - cols["acquired_land_parcels"], 0, None)
        cols["pending_land_parcels"] = pending
        cols["land_pending_percent"] = np.where(total > 0, np.round(pending / total * 100.0, 2), 0.0)
        df = pd.DataFrame(cols)[C.FEATURES]
        for f in C.INTEGER_COLUMNS:
            df[f] = np.round(df[f]).astype(np.int64)
        for f in C.CATEGORICAL:
            df[f] = df[f].astype(str)
        return df

    def effort(self, deltas: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        """MAD-scaled weighted L1 effort of each candidate."""
        w = self.weights() if weights is None else weights
        return np.abs(np.atleast_2d(deltas)) @ (w / self.mad)

    # ------------------------------------------------------------------ search
    def grid(self, x: dict) -> tuple[np.ndarray, np.ndarray]:
        """All fraction combinations over the features that can move (deltas, range)."""
        rng = self.feasible_range(x)
        active = np.flatnonzero(rng > 0)
        levels = np.array(self.config.levels, dtype=float)
        if len(active) == 0:
            return np.zeros((1, len(ACTION_FEATURES))), rng
        combos = np.array(list(itertools.product(levels, repeat=len(active))))
        deltas = np.zeros((len(combos), len(ACTION_FEATURES)))
        deltas[:, active] = combos * rng[active]
        return np.unique(self.round_deltas(deltas, rng), axis=0), rng

    def evaluate_grid(self, x: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(deltas, risks, range) for the full grid; reusable across cost weightings."""
        deltas, rng = self.grid(x)
        risks = self.predict_fn(self.build(x, deltas))
        return deltas, risks, rng

    def _smaller_values(self, j: int, dj: float) -> np.ndarray:
        """Coarse grid on [0, dj) plus every unit step just below dj."""
        unit = 1.0 if _IS_INT[j] else 0.1
        steps = self.config.fine_steps
        vals = np.concatenate([np.linspace(0, dj, steps + 1), dj - unit * np.arange(1, steps + 1)])
        vals = np.round(vals) if _IS_INT[j] else np.round(vals, 1)
        return np.unique(vals[(vals >= 0) & (vals < dj - 1e-9)])

    def _tighten(self, x: dict, d: np.ndarray, rng: np.ndarray, target: float, w: np.ndarray) -> np.ndarray:
        d = d.copy()
        for _ in range(self.config.max_tighten_steps):
            rows = []
            for j in np.flatnonzero(d > 0):
                for v in self._smaller_values(j, d[j]):
                    cand = d.copy()
                    cand[j] = v
                    rows.append(cand)
            if not rows:
                break
            cands = np.array(rows)
            risk = self.predict_fn(self.build(x, cands))
            ok = risk < target
            if not ok.any():
                break
            cost = self.effort(cands, w)
            best = int(np.flatnonzero(ok)[np.argmin(cost[ok])])
            if cost[best] >= float(self.effort(d, w)[0]) - 1e-12:
                break
            d = cands[best]
        return d

    def _result(self, x: dict, d: np.ndarray, risk0: float, risk: float, threshold: float,
                target: float, status: str, w: np.ndarray) -> RecourseResult:
        cf = self.build(x, d[None, :]).iloc[0].to_dict()
        cf = {k: _py(v) for k, v in cf.items()}
        actions = []
        per = np.abs(d) * (w / self.mad)
        for j in np.flatnonzero(d > 0):
            f = ACTION_FEATURES[j]
            actions.append(Action(
                feature=f, label=C.LABELS[f], current=float(x[f]), proposed=float(cf[f]),
                change=float(DIRECTIONS[j] * d[j]),
                direction="increase" if DIRECTIONS[j] > 0 else "decrease",
                effort=float(per[j]),
            ))
        actions.sort(key=lambda a: -a.effort)
        return RecourseResult(
            status=status, valid=bool(risk < target), original_risk=float(risk0), new_risk=float(risk),
            threshold=float(threshold), target=float(target), effort=float(per.sum()),
            n_changed=len(actions), actions=actions, counterfactual=cf,
        )

    def find(self, x: dict, threshold: float, weights: dict[str, float] | None = None,
             margin: float | None = None, precomputed: tuple | None = None) -> RecourseResult:
        """Minimal-effort valid action set for one project (raw feature dict)."""
        x = {f: _py(x[f]) for f in C.FEATURES}
        margin = self.config.margin if margin is None else margin
        target = threshold - margin
        w = self.weights(weights)
        risk0 = float(self.predict_fn(self.build(x, np.zeros((1, len(ACTION_FEATURES)))))[0])
        if risk0 < threshold:
            return self._result(x, np.zeros(len(ACTION_FEATURES)), risk0, risk0, threshold, target,
                                "not_flagged", w)
        deltas, risks, rng = precomputed if precomputed is not None else self.evaluate_grid(x)
        valid = risks < target
        if not valid.any():
            best = int(np.argmin(risks))
            return self._result(x, deltas[best], risk0, float(risks[best]), threshold, target, "infeasible", w)
        cost = self.effort(deltas, w)
        n_changed = (deltas > 0).sum(axis=1)
        idx = np.flatnonzero(valid)
        order = np.lexsort((risks[idx], n_changed[idx], cost[idx]))
        d = self._tighten(x, deltas[idx[order[0]]], rng, target, w)
        risk = float(self.predict_fn(self.build(x, d[None, :]))[0])
        return self._result(x, d, risk0, risk, threshold, target, "found", w)

    def apply_plan(self, x: dict, new_values: dict) -> pd.DataFrame:
        """Project after applying explicit new actionable values (derived recomputed)."""
        d = np.zeros((1, len(ACTION_FEATURES)))
        for j, f in enumerate(ACTION_FEATURES):
            if f in new_values:
                d[0, j] = DIRECTIONS[j] * (float(new_values[f]) - float(x[f]))
        return self.build({f: _py(x[f]) for f in C.FEATURES}, d)

    def maximal_action(self, x: dict) -> pd.DataFrame:
        """Every actionable backlog fully cleared."""
        rng = self.feasible_range(x)
        return self.build({f: _py(x[f]) for f in C.FEATURES}, rng[None, :])


def deltas_from_counterfactual(x: dict, cf: dict) -> np.ndarray:
    """Signed-direction deltas (positive = feasible move) between a project and a counterfactual."""
    return np.array([DIRECTIONS[j] * (float(cf[f]) - float(x[f])) for j, f in enumerate(ACTION_FEATURES)])
