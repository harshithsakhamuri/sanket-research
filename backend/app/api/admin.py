"""Model management (versions, comparison, retrain, rollback, model card), audit log, settings."""
from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from fastapi.responses import PlainTextResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from bhoomiguard import model_card

from ..core.errors import AppError
from ..db import AuditLog, ModelVersion, RetrainJob, User, get_db
from ..deps import ADMIN, ANY_ROLE
from ..schemas import RetrainIn, SettingsIn
from ..services import app_settings, audit
from ..services.registry import activate_version, feedback_frame, load_bundle, run_retrain_job

router = APIRouter(prefix="/api", tags=["admin"])


def _mv(db: Session, version: int) -> ModelVersion:
    mv = db.scalar(select(ModelVersion).where(ModelVersion.version == version))
    if mv is None:
        raise AppError(404, "not_found", f"Model version {version} not found")
    return mv


def _row(mv: ModelVersion) -> dict:
    return {"version": mv.version, "model_name": mv.model_name, "is_active": mv.is_active, "created_at": mv.created_at,
            "created_by": mv.created_by, "data_sha256": mv.data_sha256, "n_feedback_rows": mv.n_feedback_rows,
            "metrics": mv.metrics, "notes": mv.notes}


@router.get("/models")
def list_models(_: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> list[dict]:
    return [_row(m) for m in db.scalars(select(ModelVersion).order_by(ModelVersion.version.desc())).all()]


@router.get("/models/{version}")
def model_detail(version: int, _: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    mv = _mv(db, version)
    b = load_bundle(mv)
    test = b.c["metrics"]["test"]
    return {
        **_row(mv), "metadata": b.metadata, "calibration": b.c["calibration"], "threshold": b.c["default_threshold"],
        "threshold_table": b.c["threshold_table"], "tiers": b.c["tiers"], "conformal": b.c["conformal"],
        "rule_thresholds": b.c["rule_thresholds"], "test": test, "validation": b.c["metrics"]["validation"],
        "cv": b.c["metrics"]["cv"], "benchmark": b.c.get("benchmark_summary"),
        "confusion_matrix": {k: test["at_default_threshold"][k] for k in ("tp", "fp", "tn", "fn")},
    }


@router.get("/models/{version}/card.json")
def card_json(version: int, _: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    return model_card.build(load_bundle(_mv(db, version)).c, version)


@router.get("/models/{version}/card.md", response_class=PlainTextResponse)
def card_md(version: int, _: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> str:
    return model_card.to_markdown(model_card.build(load_bundle(_mv(db, version)).c, version))


@router.post("/models/{version}/activate")
def activate(version: int, admin: User = Depends(ADMIN), db: Session = Depends(get_db)) -> dict:
    mv = activate_version(db, version)
    audit.record(db, admin.username, "model_activated", "model", version)
    return _row(mv)


@router.get("/feedback/summary")
def feedback_summary(_: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    fb = feedback_frame(db)
    return {"usable_rows": int(len(fb)),
            "delayed": int((fb["delay_status"] == "Yes").sum()) if len(fb) else 0,
            "rule": "Outcomes for projects already in the original dataset, or duplicating a validation/test row, "
                    "are excluded so held-out evaluation stays clean."}


@router.post("/models/retrain", status_code=202)
def retrain(body: RetrainIn, background: BackgroundTasks, admin: User = Depends(ADMIN),
            db: Session = Depends(get_db)) -> dict:
    running = db.scalar(select(RetrainJob).where(RetrainJob.status.in_(["queued", "running"])))
    if running:
        raise AppError(409, "retrain_running", f"Retrain job {running.id} is already {running.status}")
    job = RetrainJob(username=admin.username, include_feedback=body.include_feedback, activate=body.activate)
    db.add(job)
    db.commit()
    audit.record(db, admin.username, "retrain_requested", "retrain_job", job.id, body.model_dump())
    background.add_task(run_retrain_job, job.id)
    return {"job_id": job.id, "status": job.status}


@router.get("/models/jobs/{job_id}")
def job_status(job_id: int, _: User = Depends(ADMIN), db: Session = Depends(get_db)) -> dict:
    job = db.get(RetrainJob, job_id)
    if job is None:
        raise AppError(404, "not_found", f"Job {job_id} not found")
    return {c: getattr(job, c) for c in ("id", "status", "created_at", "finished_at", "username", "version", "error",
                                         "include_feedback", "activate")}


@router.get("/audit")
def audit_log(_: User = Depends(ADMIN), db: Session = Depends(get_db), limit: int = Query(100, ge=1, le=1000),
              offset: int = Query(0, ge=0), action: str | None = None) -> dict:
    stmt = select(AuditLog)
    if action:
        stmt = stmt.where(AuditLog.action == action)
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(stmt.order_by(AuditLog.id.desc()).limit(limit).offset(offset)).all()
    return {"total": total, "items": [{"id": r.id, "ts": r.ts, "username": r.username, "action": r.action,
                                       "entity": r.entity, "entity_id": r.entity_id, "details": r.details} for r in rows]}


@router.get("/settings")
def get_settings_(_: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    return {**app_settings.get_all(db), "data_origin_note": app_settings.app_config().get("data_origin_note", "")}


@router.put("/settings")
def put_settings(body: SettingsIn, admin: User = Depends(ADMIN), db: Session = Depends(get_db)) -> dict:
    new = app_settings.update(db, body.model_dump(exclude_none=True))
    audit.record(db, admin.username, "settings_updated", "settings", "", body.model_dump(exclude_none=True))
    return {**new, "data_origin_note": app_settings.app_config().get("data_origin_note", "")}
