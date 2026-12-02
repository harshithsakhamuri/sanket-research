"""Batch CSV upload: validation report, scoring, drift (PSI), scored CSV download."""
from __future__ import annotations

import io
import logging

import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, UploadFile
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from bhoomiguard import config as C
from bhoomiguard import drift
from bhoomiguard.datacheck import validate_batch

from ..core.errors import AppError
from ..db import Batch, Prediction, User, get_db
from ..deps import ANY_ROLE, WRITE_ROLE
from ..services import app_settings, audit
from ..services.advice import run_batch_advice
from ..services.registry import active_bundle

router = APIRouter(prefix="/api", tags=["batch"])
log = logging.getLogger(__name__)
MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS = 20_000


def _batch_dict(b: Batch) -> dict:
    return {c: getattr(b, c) for c in ("id", "created_at", "username", "filename", "model_version", "cost_ratio",
                                       "n_rows", "n_valid", "n_invalid", "n_flagged", "validation", "drift",
                                       "advice_status", "advice_done")}


@router.post("/batch", status_code=201)
async def upload_batch(
    background: BackgroundTasks, file: UploadFile = File(...), cost_ratio: float | None = Form(None),
    user: User = Depends(WRITE_ROLE), db: Session = Depends(get_db),
) -> dict:
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_BYTES:
        raise AppError(413, "file_too_large", f"File exceeds {MAX_BYTES // (1024 * 1024)} MB")
    try:
        raw = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=False, na_values=[""])
    except Exception as exc:
        raise AppError(400, "invalid_csv", f"Could not parse CSV: {exc}")
    if len(raw) == 0:
        raise AppError(400, "empty_csv", "The CSV has no data rows")
    if len(raw) > MAX_ROWS:
        raise AppError(413, "too_many_rows", f"At most {MAX_ROWS} rows per batch")
    if cost_ratio is not None and not (0 < cost_ratio <= 100):
        raise AppError(422, "validation_error", "cost_ratio must be in (0, 100]")
    mv, b = active_bundle(db)
    clean, report = validate_batch(raw, b.categories)
    if report["missing_columns"]:
        raise AppError(422, "missing_columns", "Required columns are missing", report)
    st = app_settings.get_all(db)
    ratio = cost_ratio if cost_ratio is not None else st["default_cost_ratio"]
    batch = Batch(username=user.username, filename=file.filename or "upload.csv", model_version=mv.version,
                  cost_ratio=ratio, n_rows=report["n_rows"], n_valid=report["n_valid"], n_invalid=report["n_invalid"],
                  validation=report, drift=drift.compute(b.c["drift_reference"], clean) if len(clean) else {},
                  advice_status="none")
    db.add(batch)
    db.commit()
    if len(clean):
        scored = b.score_frame(clean[C.FEATURES], ratio)
        grouped, _ = b.explainer.explain(clean[C.FEATURES])
        ids = clean[C.ID_COL].astype(str).tolist() if C.ID_COL in clean.columns else [""] * len(clean)
        records = clean[C.FEATURES].to_dict(orient="records")
        for i, rec in enumerate(records):
            rec = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in rec.items()}
            s = grouped.iloc[i]
            top = s.abs().sort_values(ascending=False).index[:3]
            factors = [{"feature": f, "label": C.LABELS[f], "value": rec[f], "shap": float(s[f]),
                        "direction": "increases risk" if s[f] > 0 else "decreases risk",
                        "actionable": f in C.ACTIONABLE} for f in top]
            row = scored.iloc[i]
            db.add(Prediction(
                username=user.username, project_id=ids[i], district=rec["district"], current_stage=rec["current_stage"],
                model_version=mv.version, batch_id=batch.id, inputs=rec, probability=float(row.delay_probability),
                risk_tier=row.risk_tier, flagged=bool(row.flagged), threshold=float(row.threshold), cost_ratio=ratio,
                conformal_label=row.conformal_label, top_factors=factors, warnings=b.range_warnings(rec),
            ))
        batch.n_flagged = int(scored.flagged.sum())
        batch.advice_status = "pending" if batch.n_flagged else "complete"
        db.commit()
        if batch.n_flagged:
            background.add_task(run_batch_advice, batch.id, st["safety_margin"])
    audit.record(db, user.username, "batch_scored", "batch", batch.id,
                 {"rows": batch.n_rows, "valid": batch.n_valid, "flagged": batch.n_flagged,
                  "max_psi": batch.drift.get("max_psi") if batch.drift else None})
    return _batch_dict(batch)


@router.get("/batches")
def list_batches(_: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(Batch).order_by(Batch.id.desc()).limit(100)).all()
    return [{k: v for k, v in _batch_dict(b).items() if k != "validation"} for b in rows]


@router.get("/batches/{batch_id}")
def get_batch(batch_id: int, _: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    b = db.get(Batch, batch_id)
    if b is None:
        raise AppError(404, "not_found", f"Batch {batch_id} not found")
    return _batch_dict(b)


@router.get("/batches/{batch_id}/download")
def download(batch_id: int, user: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> Response:
    b = db.get(Batch, batch_id)
    if b is None:
        raise AppError(404, "not_found", f"Batch {batch_id} not found")
    rows = db.scalars(select(Prediction).where(Prediction.batch_id == batch_id).order_by(Prediction.id)).all()
    out = []
    for p in rows:
        rec = p.recourse or {}
        acts = "; ".join(f"{a['label']}: {a['current']:g} -> {a['proposed']:g}" for a in rec.get("actions", []))
        out.append({
            "project_id": p.project_id, **p.inputs, "delay_probability": round(p.probability, 6),
            "risk_tier": p.risk_tier, "flagged": p.flagged, "threshold": p.threshold, "cost_ratio": p.cost_ratio,
            "conformal_label": p.conformal_label,
            "recommended_actions_model_estimated": acts if p.flagged else "",
            "risk_after_actions_model_estimated": round(rec["new_risk"], 6) if rec and p.flagged else "",
            "action_effort": round(rec["effort"], 4) if rec and p.flagged else "",
            "advice_stability": (p.stability or {}).get("badge") or "",
            "model_version": p.model_version,
        })
    csv = pd.DataFrame(out).to_csv(index=False)
    audit.record(db, user.username, "batch_downloaded", "batch", batch_id)
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="sanket_batch_{batch_id}_scored.csv"'})


@router.get("/drift")
def drift_overview(_: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    rows = db.scalars(select(Batch).order_by(Batch.id.desc()).limit(50)).all()
    items = [{"batch_id": b.id, "created_at": b.created_at, "filename": b.filename, "n_valid": b.n_valid,
              "max_psi": (b.drift or {}).get("max_psi"), "overall_level": (b.drift or {}).get("overall_level"),
              "warnings": (b.drift or {}).get("warnings", [])} for b in rows]
    return {"thresholds": {"moderate": drift.PSI_MODERATE, "significant": drift.PSI_SIGNIFICANT}, "batches": items}
