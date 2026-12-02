"""Authentication and user management."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.errors import AppError
from ..core.security import create_token, hash_password, verify_password
from ..db import User, get_db
from ..deps import ADMIN, ANY_ROLE
from ..schemas import PasswordChange, TokenOut, UserCreate, UserOut, UserUpdate
from ..services import audit

router = APIRouter(prefix="/api", tags=["auth"])


@router.post("/auth/login", response_model=TokenOut)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)) -> TokenOut:
    user = db.scalar(select(User).where(User.username == form.username))
    if user is None or not user.is_active or not verify_password(form.password, user.hashed_password):
        audit.record(db, form.username or "?", "login_failed", "user", form.username)
        raise AppError(401, "invalid_credentials", "Incorrect username or password")
    audit.record(db, user.username, "login", "user", user.id)
    return TokenOut(access_token=create_token(user.username, user.role), role=user.role, username=user.username)


@router.get("/auth/me", response_model=UserOut)
def me(user: User = Depends(ANY_ROLE)) -> User:
    return user


@router.post("/auth/change-password")
def change_password(body: PasswordChange, user: User = Depends(ANY_ROLE), db: Session = Depends(get_db)) -> dict:
    if not verify_password(body.current_password, user.hashed_password):
        raise AppError(400, "wrong_password", "Current password is incorrect")
    user.hashed_password = hash_password(body.new_password)
    db.commit()
    audit.record(db, user.username, "password_changed", "user", user.id)
    return {"ok": True}


@router.get("/users", response_model=list[UserOut])
def list_users(_: User = Depends(ADMIN), db: Session = Depends(get_db)) -> list[User]:
    return list(db.scalars(select(User).order_by(User.id)).all())


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(body: UserCreate, admin: User = Depends(ADMIN), db: Session = Depends(get_db)) -> User:
    if db.scalar(select(User).where(User.username == body.username)):
        raise AppError(409, "conflict", f"User '{body.username}' already exists")
    u = User(username=body.username, full_name=body.full_name, role=body.role,
             hashed_password=hash_password(body.password))
    db.add(u)
    db.commit()
    audit.record(db, admin.username, "user_created", "user", u.id, {"username": u.username, "role": u.role})
    return u


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(user_id: int, body: UserUpdate, admin: User = Depends(ADMIN), db: Session = Depends(get_db)) -> User:
    u = db.get(User, user_id)
    if u is None:
        raise AppError(404, "not_found", "User not found")
    if u.id == admin.id and (body.role not in (None, "admin") or body.is_active is False):
        raise AppError(400, "self_lockout", "Admins cannot demote or deactivate themselves")
    changes = body.model_dump(exclude_none=True)
    for k, v in changes.items():
        setattr(u, k, v)
    db.commit()
    audit.record(db, admin.username, "user_updated", "user", u.id, changes)
    return u
