"""Probability calibration: choose sigmoid vs isotonic by cross-validated Brier."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

from . import config as C
from .metrics import ece, threshold_free
from .models import make_pipeline

log = logging.getLogger(__name__)
METHODS = ("sigmoid", "isotonic")


def make_calibrated(
    name: str, method: str, seed: int = C.SEED, features: list[str] | None = None
) -> CalibratedClassifierCV:
    """Pipeline wrapped in cross-fitted calibration (5 folds, single refit base model)."""
    if method not in METHODS:
        raise ValueError(f"Unknown calibration method '{method}'")
    return CalibratedClassifierCV(
        make_pipeline(name, seed, features),
        method=method,
        cv=StratifiedKFold(5, shuffle=True, random_state=seed),
        ensemble=False,
    )


def _oof_fold(est, X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = clone(est)
    m.fit(X.iloc[tr], y[tr])
    return te, m.predict_proba(X.iloc[te])[:, 1]


def oof_predictions(est, X: pd.DataFrame, y: np.ndarray, seed: int, n_jobs: int = -1) -> np.ndarray:
    """Out-of-fold probabilities of an estimator (5-fold, stratified)."""
    outer = StratifiedKFold(5, shuffle=True, random_state=seed + 1)
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_oof_fold)(est, X, y, tr, te) for tr, te in outer.split(X, y)
    )
    oof = np.zeros(len(y))
    for te, p in parts:
        oof[te] = p
    return oof


def select_method(
    name: str, X: pd.DataFrame, y: np.ndarray, seed: int = C.SEED, n_jobs: int = -1
) -> dict:
    """Nested-CV Brier/ECE for uncalibrated, sigmoid and isotonic; pick the lowest Brier."""
    report: dict[str, dict] = {}
    oof_raw = oof_predictions(make_pipeline(name, seed), X, y, seed, n_jobs)
    report["uncalibrated"] = {k: v for k, v in threshold_free(y, oof_raw).items()}
    for method in METHODS:
        oof = oof_predictions(make_calibrated(name, method, seed), X, y, seed, n_jobs)
        report[method] = {k: v for k, v in threshold_free(y, oof).items()}
        log.info("Calibration %s: CV Brier %.5f ECE %.4f", method, report[method]["brier"], ece(y, oof))
    chosen = min(METHODS, key=lambda m: report[m]["brier"])
    return {"chosen": chosen, "cv_metrics": report, "rule": "lowest 5-fold out-of-fold Brier on the training split"}
