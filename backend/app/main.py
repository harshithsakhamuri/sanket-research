"""FastAPI entry point: ``uvicorn app.main:app`` (run from ``backend/``)."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

import bhoomiguard
from bhoomiguard.data import DatasetError, dataset_sha256

from .api import admin, auth, batch, insights, predict
from .core import errors
from .core.config import get_settings
from .core.security import hash_password
from .db import ModelVersion, SessionLocal, User, init_db

log = logging.getLogger("bhoomiguard.api")


def seed_users() -> None:
    s = get_settings()
    db = SessionLocal()
    try:
        for name, role, pw in (("admin", "admin", s.seed_admin_password), ("officer", "officer", s.seed_officer_password),
                               ("viewer", "viewer", s.seed_viewer_password)):
            if pw and db.scalar(select(User).where(User.username == name)) is None:
                db.add(User(username=name, full_name=name.title(), role=role, hashed_password=hash_password(pw)))
                log.info("Seeded user '%s' (%s)", name, role)
        db.commit()
        if db.scalar(select(User)) is None:
            log.error("No users exist. Set SEED_ADMIN_PASSWORD in backend/.env or run `python -m app.cli create-user`.")
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_: FastAPI):
    s = get_settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        log.info("Dataset SHA-256 %s", dataset_sha256())
    except (DatasetError, FileNotFoundError) as exc:
        log.error("Dataset problem: %s", exc)
        raise
    init_db()
    seed_users()
    db = SessionLocal()
    try:
        if db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True))) is None:
            log.warning("No active model. Run `make train` (python -m app.cli train) before predicting.")
    finally:
        db.close()
    yield


app = FastAPI(title="SANKET API", version=bhoomiguard.__version__, lifespan=lifespan,
              description="Delay-risk prediction with tested, uncertainty-aware, prioritised advice.")
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_list, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["Content-Disposition"])
errors.install(app)
for r in (auth.router, predict.router, batch.router, insights.router, admin.router):
    app.include_router(r)


@app.get("/api/health", tags=["health"])
def health() -> dict:
    db = SessionLocal()
    try:
        mv = db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
        return {"status": "ok", "version": bhoomiguard.__version__, "model_loaded": mv is not None,
                "model_version": mv.version if mv else None, "data_sha256": dataset_sha256()}
    finally:
        db.close()
