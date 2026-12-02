"""Command line: ``python -m app.cli {train,bootstrap,create-user}`` (run from ``backend/``)."""
from __future__ import annotations

import argparse
import getpass
import logging

from sqlalchemy import select

from .core.config import get_settings
from .core.security import ROLES, hash_password
from .db import ModelVersion, SessionLocal, User, init_db
from .main import seed_users
from .services.registry import train_version


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="app.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train and activate a new model version from the dataset")
    t.add_argument("--no-feedback", action="store_true")
    sub.add_parser("bootstrap", help="create tables, seed users, train v1 if no model exists")
    u = sub.add_parser("create-user")
    u.add_argument("username")
    u.add_argument("role", choices=ROLES)
    args = ap.parse_args(argv)
    logging.basicConfig(level=get_settings().log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    init_db()
    db = SessionLocal()
    try:
        if args.cmd == "train":
            mv = train_version(db, "cli", include_feedback=not args.no_feedback, activate=True)
            print(f"Trained and activated model v{mv.version} ({mv.model_name}); test AUC {mv.metrics['test_auc']:.4f}")
        elif args.cmd == "bootstrap":
            seed_users()
            if db.scalar(select(ModelVersion)) is None:
                mv = train_version(db, "bootstrap", include_feedback=False, activate=True)
                print(f"Trained model v{mv.version}")
            else:
                print("Model already present; nothing to train")
        elif args.cmd == "create-user":
            if db.scalar(select(User).where(User.username == args.username)):
                raise SystemExit(f"User {args.username} exists")
            pw = getpass.getpass("Password (min 8 chars): ")
            if len(pw) < 8:
                raise SystemExit("Password too short")
            db.add(User(username=args.username, full_name=args.username, role=args.role, hashed_password=hash_password(pw)))
            db.commit()
            print(f"Created {args.role} '{args.username}'")
    finally:
        db.close()


if __name__ == "__main__":
    main()
