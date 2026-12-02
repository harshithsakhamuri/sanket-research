"""Application settings loaded from environment / ``backend/.env``."""
from __future__ import annotations

import logging
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from bhoomiguard import config as C

BACKEND_DIR = C.BACKEND_DIR
log = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(BACKEND_DIR / ".env"), env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    secret_key: str = ""
    access_token_expire_minutes: int = 480
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'bhoomiguard.db').as_posix()}"
    models_dir: Path = BACKEND_DIR / "models_store"
    uploads_dir: Path = BACKEND_DIR / "uploads"
    app_config_path: Path = BACKEND_DIR / "config" / "app_config.json"
    results_dir: Path = C.RESULTS_DIR
    figures_dir: Path = C.FIGURES_DIR
    benchmark_path: Path = C.RESULTS_DIR / "cv_benchmark.json"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"

    # Users created at first start-up (only those with a password set).
    seed_admin_password: str = ""
    seed_officer_password: str = ""
    seed_viewer_password: str = ""

    # Training (overridable for fast test runs).
    train_model_override: str = ""
    train_n_bootstrap: int = C.N_BOOTSTRAP
    train_n_jobs: int = -1
    advice_n_jobs: int = -1

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    if not s.secret_key:
        s.secret_key = secrets.token_urlsafe(48)
        log.warning("SECRET_KEY not set: using a random per-process key (tokens expire on restart).")
    return s
