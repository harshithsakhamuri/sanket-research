"""FastAPI dependencies: DB session, current user and role checks."""
from __future__ import annotations

from collections.abc import Callable

import jwt
from fastapi import Depends
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from .core.errors import AppError
from .core.security import decode_token
from .db import User, get_db

oauth2 = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)


def current_user(token: str | None = Depends(oauth2), db: Session = Depends(get_db)) -> User:
    if not token:
        raise AppError(401, "not_authenticated", "Authentication required")
    try:
        payload = decode_token(token)
    except jwt.ExpiredSignatureError:
        raise AppError(401, "token_expired", "Session expired; please log in again")
    except jwt.PyJWTError:
        raise AppError(401, "invalid_token", "Invalid authentication token")
    user = db.scalar(select(User).where(User.username == payload.get("sub")))
    if user is None or not user.is_active:
        raise AppError(401, "invalid_user", "User not found or inactive")
    return user


def require(*roles: str) -> Callable[..., User]:
    """Dependency factory allowing only the given roles."""

    def _dep(user: User = Depends(current_user)) -> User:
        if user.role not in roles:
            raise AppError(403, "forbidden", f"Role '{user.role}' may not perform this action",
                           {"required_roles": list(roles)})
        return user

    return _dep


ANY_ROLE = require("admin", "officer", "viewer")
WRITE_ROLE = require("admin", "officer")
ADMIN = require("admin")
