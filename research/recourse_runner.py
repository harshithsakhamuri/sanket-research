"""Parallel recourse search over many projects (grid computed once per project,
then reused for every margin and cost-weight variant)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from bhoomiguard import config as C
from bhoomiguard.recourse import ACTION_FEATURES, RecourseEngine, deltas_from_counterfactual

WEIGHT_SCHEMES: dict[str, dict[str, float]] = {
    "parcels_x5": {"acquired_land_parcels": 5.0},
    "legal_x3_objections_x2": {"legal_cases": 3.0, "objections_count": 2.0},
    "admin_half": {"documents_pending": 0.5, "approval_pending_days": 0.5},
}
MARGINS = [0.0, 0.025, 0.05, 0.10]


def random_schemes(n: int = 20, seed: int = C.SEED) -> dict[str, dict[str, float]]:
    """Log-uniform weights in [0.5, 2] per actionable feature."""
    rng = np.random.default_rng(seed)
    return {f"random_{i:02d}": dict(zip(ACTION_FEATURES, np.exp(rng.uniform(np.log(0.5), np.log(2.0), len(ACTION_FEATURES))).round(4).tolist()))
            for i in range(n)}


def _compact(eng: RecourseEngine, x: dict, r) -> dict:
    d = deltas_from_counterfactual(x, r.counterfactual)
    return {"status": r.status, "valid": r.valid, "original_risk": r.original_risk, "new_risk": r.new_risk,
            "effort": r.effort, "effort_uniform": float(eng.effort(d)[0]), "n_changed": r.n_changed,
            "features": [a.feature for a in r.actions], "cf": r.counterfactual}


def _worker(model, mad: dict, items: list[tuple[str, dict]], threshold: float,
            schemes: dict[str, dict], margins: list[float]) -> list[dict]:
    eng = RecourseEngine(lambda X: model.predict_proba(X[C.FEATURES])[:, 1], mad)
    out = []
    for pid, x in items:
        pre = eng.evaluate_grid(x)
        rec: dict = {"id": pid}
        for m in margins:
            rec[f"margin_{m}"] = _compact(eng, x, eng.find(x, threshold, margin=m, precomputed=pre))
        for name, w in schemes.items():
            rec[f"w_{name}"] = _compact(eng, x, eng.find(x, threshold, weights=w, precomputed=pre))
        out.append(rec)
    return out


def run(model, mad: dict, X: pd.DataFrame, ids: list[str], threshold: float,
        schemes: dict[str, dict] | None = None, margins: list[float] | None = None,
        n_jobs: int = -1, chunk: int = 20) -> list[dict]:
    """Recourse for every row of ``X`` (raw features), in input order."""
    items = [(pid, {f: (v.item() if isinstance(v, np.generic) else v) for f, v in row.items()})
             for pid, row in zip(ids, X[C.FEATURES].to_dict(orient="records"))]
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_worker)(model, mad, ch, threshold, schemes or {}, margins or [0.0]) for ch in chunks
    )
    return [r for p in parts for r in p]
