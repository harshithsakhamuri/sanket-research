"""Audit log writer."""
from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from ..db import AuditLog

log = logging.getLogger("audit")


def record(db: Session, username: str, action: str, entity: str = "", entity_id: str | int = "",
           details: dict | None = None, commit: bool = True) -> None:
    db.add(AuditLog(username=username, action=action, entity=entity, entity_id=str(entity_id),
                    details=details or {}))
    if commit:
        db.commit()
    log.info("%s %s %s:%s", username, action, entity, entity_id)
