"""Batch advice: recourse, rule comparison and stability for flagged batch rows (background)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sqlalchemy import select

from bhoomiguard import config as C
from bhoomiguard.bundle import stability_badge
from bhoomiguard.recourse import RecourseEngine

from ..core.config import get_settings
from ..db import Batch, ModelVersion, Prediction, SessionLocal
from .registry import load_bundle

log = logging.getLogger(__name__)


def _worker(model, mad: dict, items: list[tuple[int, dict]], threshold: float, margin: float) -> list[tuple[int, dict]]:
    eng = RecourseEngine(lambda X: model.predict_proba(X[C.FEATURES])[:, 1], mad)
    out = []
    for pid, x in items:
        r = eng.find(x, threshold, margin=margin)
        d = r.to_dict()
        d["margin"] = margin
        out.append((pid, d))
    return out


def compute_advice(bundle, rows: list[Prediction], margin: float, n_jobs: int) -> None:
    """Fill recourse / rule_advice / stability on prediction rows in place."""
    if not rows:
        return
    by_t: dict[float, list[Prediction]] = {}
    for r in rows:
        by_t.setdefault(r.threshold, []).append(r)
    for t, group in by_t.items():
        items = [(r.id, {f: r.inputs[f] for f in C.FEATURES}) for r in group]
        chunks = [items[i:i + 10] for i in range(0, len(items), 10)]
        if len(chunks) > 1 and n_jobs != 1:
            parts = Parallel(n_jobs=n_jobs)(delayed(_worker)(bundle.model, bundle.c["mad"], ch, t, margin)
                                            for ch in chunks)
        else:
            parts = [_worker(bundle.model, bundle.c["mad"], ch, t, margin) for ch in chunks]
        res = dict(p for part in parts for p in part)
        cfs = pd.DataFrame([res[r.id]["counterfactual"] for r in group])[C.FEATURES]
        boots = bundle.c.get("bootstrap_models") or []
        valid = np.column_stack([m.predict_proba(cfs)[:, 1] < t for m in boots]) if boots else None
        eng = bundle.engine(margin)
        for i, r in enumerate(group):
            r.recourse = res[r.id]
            r.rule_advice = bundle.rule_comparison({f: r.inputs[f] for f in C.FEATURES}, t, eng)
            if valid is not None:
                share = float(valid[i].mean())
                r.stability = {"n_models": len(boots), "n_valid": int(valid[i].sum()), "share": share,
                               "badge": stability_badge(share)}


def run_batch_advice(batch_id: int, margin: float) -> None:
    """Background task: compute advice for every flagged row of a batch."""
    db = SessionLocal()
    try:
        batch = db.get(Batch, batch_id)
        batch.advice_status = "running"
        db.commit()
        mv = db.scalar(select(ModelVersion).where(ModelVersion.version == batch.model_version))
        bundle = load_bundle(mv)
        rows = db.scalars(select(Prediction).where(Prediction.batch_id == batch_id, Prediction.flagged.is_(True))).all()
        compute_advice(bundle, list(rows), margin, get_settings().advice_n_jobs)
        batch.advice_status = "complete"
        batch.advice_done = len(rows)
        db.commit()
        log.info("Batch %d: advice computed for %d flagged rows", batch_id, len(rows))
    except Exception:
        log.exception("Batch advice failed for batch %s", batch_id)
        db.rollback()
        batch = db.get(Batch, batch_id)
        batch.advice_status = "failed"
        db.commit()
    finally:
        db.close()
