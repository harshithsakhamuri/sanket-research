"""Shared fixtures. Everything runs on the real dataset; nothing is simulated."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
for _p in (BACKEND, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ["PYTHONPATH"] = str(BACKEND) + os.pathsep + os.environ.get("PYTHONPATH", "")

# API test configuration (must be set before app modules are imported).
_TMP = Path(tempfile.mkdtemp(prefix="bhoomiguard_test_"))
os.environ.update({
    "DATABASE_URL": f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    "MODELS_DIR": str(_TMP / "models"),
    "SECRET_KEY": "test-secret-key-not-for-production-0123456789",
    "SEED_ADMIN_PASSWORD": "admin-pass-123",
    "SEED_OFFICER_PASSWORD": "officer-pass-123",
    "SEED_VIEWER_PASSWORD": "viewer-pass-123",
    "TRAIN_MODEL_OVERRIDE": "lr",
    "TRAIN_N_BOOTSTRAP": "3",
    "TRAIN_N_JOBS": "2",
    "ADVICE_N_JOBS": "1",
    "LOG_LEVEL": "WARNING",
})

from bhoomiguard import config as C  # noqa: E402
from bhoomiguard.data import features, load_dataset, mad, split_indices, target  # noqa: E402


@pytest.fixture(scope="session")
def df():
    return load_dataset()


@pytest.fixture(scope="session")
def parts(df):
    s = split_indices(df)
    return {k: df.iloc[getattr(s, k)].reset_index(drop=True) for k in ("train", "val", "test")}


@pytest.fixture(scope="session")
def lr_model(parts):
    """Calibrated logistic regression on the training split (fast, real data)."""
    from bhoomiguard.training import fit_calibrated
    return fit_calibrated("lr", "sigmoid", features(parts["train"]), target(parts["train"]), C.SEED, n_jobs=1)


@pytest.fixture(scope="session")
def lr_threshold(parts, lr_model):
    from bhoomiguard.decision import cost_threshold
    p = lr_model.predict_proba(features(parts["val"]))[:, 1]
    return cost_threshold(target(parts["val"]), p, C.DEFAULT_COST_RATIO)["threshold"]


@pytest.fixture(scope="session")
def mads(parts):
    return {f: mad(parts["train"][f]) for f in C.NUMERIC}


@pytest.fixture(scope="session")
def flagged_test(parts, lr_model, lr_threshold):
    X = features(parts["test"])
    p = lr_model.predict_proba(X)[:, 1]
    idx = np.flatnonzero(p >= lr_threshold)
    rng = np.random.default_rng(C.SEED)
    pick = rng.choice(idx, size=min(40, len(idx)), replace=False)
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in X.iloc[i].to_dict().items()} for i in pick]
