"""Model registry: versioned bundles on disk + DB rows, training, activation, rollback."""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from bhoomiguard import config as C
from bhoomiguard import model_card
from bhoomiguard.benchmark import load_or_run_benchmark
from bhoomiguard.bundle import ModelBundle, load_cached
from bhoomiguard.data import dataset_sha256, load_dataset, split_indices
from bhoomiguard.training import train_bundle

from ..core.config import get_settings
from ..core.errors import AppError
from ..db import ModelVersion, Prediction, RetrainJob, SessionLocal

log = logging.getLogger(__name__)
_train_lock = threading.Lock()


def _bundle_path(version: int) -> Path:
    return get_settings().models_dir / f"v{version}" / "bundle.joblib"


def active_version(db: Session) -> ModelVersion:
    mv = db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
    if mv is None:
        raise AppError(503, "no_model", "No trained model is active. Run `make train` (python -m app.cli train).")
    return mv


def load_bundle(mv: ModelVersion) -> ModelBundle:
    p = Path(mv.path)
    if not p.is_file():
        raise AppError(503, "model_missing", f"Model file for v{mv.version} is missing: {p}")
    return load_cached(str(p), p.stat().st_mtime)


def active_bundle(db: Session) -> tuple[ModelVersion, ModelBundle]:
    mv = active_version(db)
    return mv, load_bundle(mv)


def feedback_frame(db: Session) -> pd.DataFrame:
    """Officer-recorded outcomes usable for retraining.

    Excludes projects whose id appears in the original dataset, and rows whose
    features duplicate a validation/test row, so held-out evaluation stays clean.
    Latest outcome per project id wins.
    """
    rows = db.scalars(select(Prediction).where(Prediction.outcome.is_not(None))
                      .order_by(Prediction.outcome_recorded_at)).all()
    if not rows:
        return pd.DataFrame(columns=C.FEATURES + [C.TARGET])
    recs = {}
    for r in rows:
        key = r.project_id or f"pred-{r.id}"
        recs[key] = {**{f: r.inputs[f] for f in C.FEATURES}, C.TARGET: r.outcome, "_pid": r.project_id}
    fb = pd.DataFrame(list(recs.values()))
    df = load_dataset()
    fb = fb[~fb["_pid"].isin(set(df[C.ID_COL]))]
    s = split_indices(df)
    held = df.iloc[list(s.val) + list(s.test)][C.FEATURES]
    key_cols = C.FEATURES
    held_keys = set(map(tuple, held[key_cols].astype(str).to_numpy()))
    fb = fb[[tuple(x) not in held_keys for x in fb[key_cols].astype(str).to_numpy()]]
    return fb.drop(columns="_pid").reset_index(drop=True)


def _write_version_files(comps: dict, version: int) -> Path:
    path = _bundle_path(version)
    ModelBundle(comps).save(path)
    card = model_card.build(comps, version)
    (path.parent / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
    (path.parent / "model_card.md").write_text(model_card.to_markdown(card))
    (path.parent / "metadata.json").write_text(json.dumps(comps["metadata"], indent=2, default=str))
    return path


def summary_metrics(comps: dict) -> dict:
    t = comps["metrics"]["test"]
    return {"test_auc": t["auc"], "test_pr_auc": t["pr_auc"], "test_brier": t["brier"], "test_ece": t["ece"],
            "threshold": comps["default_threshold"]["threshold"], "cost_ratio": comps["default_cost_ratio"],
            "calibration": comps["calibration"]["chosen"], "conformal_coverage": t["conformal"]["coverage"],
            "cv": comps["metrics"].get("cv")}


def train_version(db: Session, username: str, include_feedback: bool, activate: bool,
                  model_name: str | None = None) -> ModelVersion:
    """Train a new version (CV-selected model family, or the active one's) and register it."""
    s = get_settings()
    with _train_lock:
        df = load_dataset()
        current = db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
        if s.train_model_override:
            # Explicit override (fast test runs): no CV selection is claimed.
            bench = None
            model_name = model_name or s.train_model_override
        else:
            bench = load_or_run_benchmark(s.benchmark_path, df)
            if model_name is None:
                model_name = current.model_name if current else bench["selected_model"]
        fb = feedback_frame(db) if include_feedback else None
        comps = train_bundle(df, model_name, benchmark=bench, feedback=fb, n_bootstrap=s.train_n_bootstrap,
                             n_jobs=s.train_n_jobs)
        last = db.scalar(select(ModelVersion).order_by(ModelVersion.version.desc()))
        version = (last.version + 1) if last else 1
        path = _write_version_files(comps, version)
        mv = ModelVersion(version=version, model_name=model_name, path=str(path), is_active=False,
                          created_by=username, data_sha256=dataset_sha256(),
                          n_feedback_rows=int(comps["metadata"]["n_feedback_rows"]),
                          metrics=summary_metrics(comps),
                          notes="override: " + s.train_model_override if s.train_model_override else "")
        db.add(mv)
        db.commit()
        if activate or last is None:
            activate_version(db, version)
        log.info("Registered model v%d (%s), feedback rows %d", version, model_name, mv.n_feedback_rows)
        return mv


def activate_version(db: Session, version: int) -> ModelVersion:
    mv = db.scalar(select(ModelVersion).where(ModelVersion.version == version))
    if mv is None:
        raise AppError(404, "not_found", f"Model version {version} not found")
    if not Path(mv.path).is_file():
        raise AppError(409, "model_missing", f"Model file for v{version} is missing")
    for other in db.scalars(select(ModelVersion).where(ModelVersion.is_active.is_(True))).all():
        other.is_active = False
    mv.is_active = True
    db.commit()
    return mv


def run_retrain_job(job_id: int) -> None:
    """Background task body: train, register, update job status."""
    db = SessionLocal()
    try:
        job = db.get(RetrainJob, job_id)
        job.status = "running"
        db.commit()
        mv = train_version(db, job.username, job.include_feedback, job.activate)
        job.status, job.version = "done", mv.version
    except Exception as exc:  # recorded on the job, surfaced via the API
        log.exception("Retrain job %s failed", job_id)
        db.rollback()
        job = db.get(RetrainJob, job_id)
        job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
    finally:
        job.finished_at = datetime.now(timezone.utc)
        db.commit()
        db.close()
