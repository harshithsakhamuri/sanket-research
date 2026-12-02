"""Single-project prediction, what-if simulation, history, outcomes and PDF reports."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bhoomiguard import config as C

from ..core.errors import AppError
from ..db import Prediction, User, get_db
from ..deps import ANY_ROLE, WRITE_ROLE
from ..schemas import OutcomeIn, PredictIn, PredictionDetail, PredictionSummary, WhatIfIn
from ..services import app_settings, audit
from ..services.registry import active_bundle, load_bundle
from ..services.reports import build_pdf

router = APIRouter(prefix="/api", tags=["predict"])


def check_categories(body, bundle) -> None:
    errs = []
    for c in C.CATEGORICAL:
        if getattr(body, c) not in bundle.categories[c]:
            errs.append({"field": c, "message": f"Unknown value '{getattr(body, c)}'",
                         "allowed": bundle.categories[c]})
    if errs:
        raise AppError(422, "validation_error", "Unknown category value", errs)


@router.get("/schema")
def schema(_: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    """Field schema for forms and sliders: categories, ranges, actionable/immutable."""
    mv, b = active_bundle(db)
    return {"model_version": mv.version, "categories": b.categories, "ranges": b.c["feature_ranges"],
            "labels": C.LABELS, "actionable": C.ACTIONABLE, "immutable": C.IMMUTABLE, "derived": C.DERIVED,
            "settings": app_settings.get_all(db)}


@router.post("/predict")
def predict(body: PredictIn, user: User = Depends(WRITE_ROLE), db: Session = Depends(get_db)) -> dict:
    mv, b = active_bundle(db)
    check_categories(body, b)
    st = app_settings.get_all(db)
    ratio = body.cost_ratio if body.cost_ratio is not None else st["default_cost_ratio"]
    margin = body.safety_margin if body.safety_margin is not None else st["safety_margin"]
    res = b.assess(body.model_dump(), ratio, margin)
    p = Prediction(
        username=user.username, project_id=body.project_id, district=body.district,
        current_stage=body.current_stage, model_version=mv.version, inputs=res["input"],
        probability=res["probability"], risk_tier=res["risk_tier"], flagged=res["flagged"],
        threshold=res["threshold"], cost_ratio=res["cost_ratio"], conformal_label=res["conformal"]["label"],
        top_factors=res["top_factors"], recourse=res["recourse"], rule_advice=res["rule_advice"],
        stability=res["stability"], warnings=res["warnings"],
    )
    db.add(p)
    db.commit()
    audit.record(db, user.username, "prediction", "prediction", p.id,
                 {"project_id": body.project_id, "probability": round(p.probability, 4), "model_version": mv.version})
    res["model_version"] = mv.version
    return {"id": p.id, "created_at": p.created_at, **res}


@router.post("/predict/whatif")
def whatif(body: WhatIfIn, _: User = Depends(WRITE_ROLE), db: Session = Depends(get_db)) -> dict:
    """Live risk for the simulator; nothing is stored."""
    mv, b = active_bundle(db)
    check_categories(body, b)
    st = app_settings.get_all(db)
    ratio = body.cost_ratio if body.cost_ratio is not None else st["default_cost_ratio"]
    return {"model_version": mv.version, **b.quick(body.model_dump(), ratio)}


@router.get("/predictions")
def list_predictions(
    _: User = Depends(ANY_ROLE), db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
    flagged: bool | None = None, tier: str | None = None, district: str | None = None,
    batch_id: int | None = None, has_outcome: bool | None = None, q: str | None = Query(None, max_length=64),
) -> dict:
    stmt = select(Prediction)
    if flagged is not None:
        stmt = stmt.where(Prediction.flagged.is_(flagged))
    if tier:
        stmt = stmt.where(Prediction.risk_tier == tier)
    if district:
        stmt = stmt.where(Prediction.district == district)
    if batch_id is not None:
        stmt = stmt.where(Prediction.batch_id == batch_id)
    if has_outcome is not None:
        stmt = stmt.where(Prediction.outcome.is_not(None) if has_outcome else Prediction.outcome.is_(None))
    if q:
        stmt = stmt.where(Prediction.project_id.ilike(f"%{q}%"))
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(stmt.order_by(Prediction.id.desc()).limit(limit).offset(offset)).all()
    return {"total": total, "items": [PredictionSummary.model_validate(r).model_dump() for r in rows]}


def _get(db: Session, pid: int) -> Prediction:
    p = db.get(Prediction, pid)
    if p is None:
        raise AppError(404, "not_found", f"Prediction {pid} not found")
    return p


@router.get("/predictions/{pid}", response_model=PredictionDetail)
def get_prediction(pid: int, _: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> Prediction:
    return _get(db, pid)


@router.post("/predictions/{pid}/outcome", response_model=PredictionDetail)
def record_outcome(pid: int, body: OutcomeIn, user: User = Depends(WRITE_ROLE), db: Session = Depends(get_db)) -> Prediction:
    p = _get(db, pid)
    p.outcome, p.outcome_notes = body.outcome, body.notes
    p.outcome_recorded_at, p.outcome_recorded_by = datetime.now(timezone.utc), user.username
    db.commit()
    audit.record(db, user.username, "outcome_recorded", "prediction", p.id, {"outcome": body.outcome})
    return p


@router.get("/predictions/{pid}/report.pdf")
def report(pid: int, user: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> Response:
    from ..db import ModelVersion
    p = _get(db, pid)
    mv = db.scalar(select(ModelVersion).where(ModelVersion.version == p.model_version))
    meta = load_bundle(mv).metadata if mv else {}
    pdf = build_pdf(p, meta)
    audit.record(db, user.username, "report_downloaded", "prediction", p.id)
    name = f"sanket_{p.project_id or p.id}.pdf"
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{name}"'})
