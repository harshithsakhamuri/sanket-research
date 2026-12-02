"""Officer-facing defaults stored in the database, and the static app config file."""
from __future__ import annotations

import json

from sqlalchemy.orm import Session

from bhoomiguard import config as C

from ..core.config import get_settings
from ..db import AppSetting

DEFAULTS = {"default_cost_ratio": C.DEFAULT_COST_RATIO, "default_capacity": 25, "safety_margin": 0.0}


def get_all(db: Session) -> dict:
    out = dict(DEFAULTS)
    for row in db.query(AppSetting).all():
        out[row.key] = row.value.get("v")
    return out


def update(db: Session, values: dict) -> dict:
    for k, v in values.items():
        if v is None or k not in DEFAULTS:
            continue
        row = db.get(AppSetting, k)
        if row is None:
            db.add(AppSetting(key=k, value={"v": v}))
        else:
            row.value = {"v": v}
    db.commit()
    return get_all(db)


def app_config() -> dict:
    """Static config file (``backend/config/app_config.json``); without it the data origin text is the
    synthetic-benchmark note of ``bhoomiguard.config``."""
    p = get_settings().app_config_path
    if not p.is_file():
        return {"data_origin_note": C.DATA_ORIGIN_NOTE}
    return json.loads(p.read_text(encoding="utf-8"))
