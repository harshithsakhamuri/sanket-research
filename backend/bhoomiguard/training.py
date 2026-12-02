"""Train the production bundle with the leakage-safe protocol.

1. Stratified 60/20/20 split (fixed seed).
2. Calibration method (sigmoid vs isotonic) chosen by nested-CV Brier on train.
3. Cross-fitted calibrated model fitted on train (+ optional feedback rows).
4. Cost threshold, risk tiers and conformal quantile tuned on validation only.
5. Test split used once, for reporting.
"""
from __future__ import annotations

import logging
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from .calibration import make_calibrated, select_method
from .conformal import SplitConformal
from .data import dataset_sha256, features, mad, split_indices, target
from .decision import COST_RATIO_GRID, cost_threshold, tune_tiers
from .drift import reference as drift_reference
from .metrics import at_threshold, reliability_table, threshold_free
from .models import MODEL_LABELS, describe_model, make_pipeline
from .rules import fit_thresholds

log = logging.getLogger(__name__)


def fit_calibrated(name: str, method: str, X: pd.DataFrame, y: np.ndarray, seed: int, n_jobs: int = 5):
    """Fit the cross-fitted calibrated pipeline."""
    model = make_calibrated(name, method, seed)
    model.set_params(n_jobs=n_jobs)
    model.fit(X, y)
    return model


def _bootstrap_fit(name: str, method: str, X: pd.DataFrame, y: np.ndarray, seed: int, b: int):
    rng = np.random.default_rng(seed + 1000 + b)
    idx = rng.integers(0, len(y), len(y))
    return fit_calibrated(name, method, X.iloc[idx].reset_index(drop=True), y[idx], seed + b, n_jobs=1)


def bootstrap_models(name: str, method: str, X: pd.DataFrame, y: np.ndarray, seed: int,
                     n: int = C.N_BOOTSTRAP, n_jobs: int = -1) -> list:
    """``n`` calibrated retrains on bootstrap resamples of the training split."""
    return Parallel(n_jobs=n_jobs)(delayed(_bootstrap_fit)(name, method, X, y, seed, b) for b in range(n))


def feature_ranges(train: pd.DataFrame) -> dict:
    """Observed ranges for UI bounds and out-of-range warnings."""
    return {
        f: {"min": float(train[f].min()), "max": float(train[f].max()),
            "q01": float(train[f].quantile(0.01)), "q99": float(train[f].quantile(0.99)),
            "median": float(train[f].median())}
        for f in C.NUMERIC
    }


def train_bundle(
    df: pd.DataFrame,
    model_name: str,
    seed: int = C.SEED,
    default_cost_ratio: float = C.DEFAULT_COST_RATIO,
    feedback: pd.DataFrame | None = None,
    n_bootstrap: int = C.N_BOOTSTRAP,
    benchmark: dict | None = None,
    n_jobs: int = -1,
) -> dict:
    """Train every production component and return them as a plain dict."""
    t0 = time.perf_counter()
    split = split_indices(df, seed)
    train = df.iloc[split.train].reset_index(drop=True)
    val = df.iloc[split.val].reset_index(drop=True)
    test = df.iloc[split.test].reset_index(drop=True)
    n_feedback = 0
    if feedback is not None and len(feedback):
        fb = feedback[C.FEATURES + [C.TARGET]].copy()
        n_feedback = len(fb)
        train = pd.concat([train, fb], ignore_index=True)
        log.info("Added %d feedback rows to the training split", n_feedback)
    Xtr, ytr = features(train), target(train)
    Xva, yva = features(val), target(val)
    Xte, yte = features(test), target(test)

    calib = select_method(model_name, Xtr, ytr, seed, n_jobs)
    method = calib["chosen"]
    model = fit_calibrated(model_name, method, Xtr, ytr, seed)
    raw = make_pipeline(model_name, seed).fit(Xtr, ytr)

    p_va = model.predict_proba(Xva)[:, 1]
    p_te = model.predict_proba(Xte)[:, 1]
    p_te_raw = raw.predict_proba(Xte)[:, 1]

    default_thr = cost_threshold(yva, p_va, default_cost_ratio)
    table = [cost_threshold(yva, p_va, r) for r in COST_RATIO_GRID]
    tiers = tune_tiers(yva, p_va)
    conformal = SplitConformal.fit(p_va, yva, C.CONFORMAL_ALPHA)

    t = default_thr["threshold"]
    tier_names = ["Low", "Medium", "High", "Critical"]
    te_tiers = np.array([tiers.tier(p, t) for p in p_te])
    tier_rates = [
        {"tier": name, "n": int((te_tiers == name).sum()),
         "observed_delay_rate": float(yte[te_tiers == name].mean()) if (te_tiers == name).any() else None}
        for name in tier_names
    ]
    test_metrics = {
        **threshold_free(yte, p_te),
        "at_default_threshold": at_threshold(yte, p_te, t),
        "uncalibrated": threshold_free(yte, p_te_raw),
        "conformal": conformal.evaluate(p_te, yte),
        "tier_rates": tier_rates,
        "reliability": reliability_table(yte, p_te),
        "reliability_uncalibrated": reliability_table(yte, p_te_raw),
    }
    val_metrics = {**threshold_free(yva, p_va), "at_default_threshold": at_threshold(yva, p_va, t)}

    log.info("Training %d bootstrap models", n_bootstrap)
    boots = bootstrap_models(model_name, method, Xtr, ytr, seed, n_bootstrap, n_jobs) if n_bootstrap else []

    cv_summary = None
    if benchmark is not None:
        cv_summary = next((r for r in benchmark["summary"] if r["model"] == model_name), None)

    rng = np.random.default_rng(seed)
    background = Xtr.iloc[rng.choice(len(Xtr), size=min(200, len(Xtr)), replace=False)].reset_index(drop=True)
    libs = {}
    for pkg in ("scikit-learn", "lightgbm", "xgboost", "shap", "pandas", "numpy"):
        try:
            libs[pkg] = pkg_version(pkg)
        except Exception:  # pragma: no cover
            libs[pkg] = "unknown"

    meta = {
        "model_name": model_name,
        "model_label": MODEL_LABELS.get(model_name, model_name),
        "model_description": describe_model(model_name),
        "calibration_method": method,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_path": str(C.DATA_PATH.relative_to(C.PROJECT_ROOT)) if C.DATA_PATH.is_relative_to(C.PROJECT_ROOT) else str(C.DATA_PATH),
        "data_sha256": dataset_sha256(),
        "seed": seed,
        "split": {"train": int(len(split.train)), "validation": int(len(split.val)),
                  "test": int(len(split.test)), "proportions": list(C.SPLIT)},
        "n_train_rows": int(len(train)),
        "n_feedback_rows": int(n_feedback),
        "features": C.FEATURES,
        "actionable": C.ACTIONABLE,
        "immutable": C.IMMUTABLE,
        "derived": C.DERIVED,
        "selection_rule": benchmark["selection_rule"] if benchmark else None,
        "python": platform.python_version(),
        "libraries": libs,
        "training_seconds": None,
    }
    bundle = {
        "format_version": 1,
        "model_name": model_name,
        "model": model,
        "bootstrap_models": boots,
        "val_p": p_va,
        "val_y": yva,
        "calibration": calib,
        "default_cost_ratio": float(default_cost_ratio),
        "default_threshold": default_thr,
        "threshold_table": table,
        "tiers": tiers.to_dict(),
        "conformal": conformal.to_dict(),
        "rule_thresholds": fit_thresholds(train),
        "mad": {f: mad(train[f]) for f in C.NUMERIC},
        "shap_background": background,
        "drift_reference": drift_reference(train),
        "categories": {c: sorted(train[c].astype(str).unique().tolist()) for c in C.CATEGORICAL},
        "feature_ranges": feature_ranges(train),
        "metrics": {"test": test_metrics, "validation": val_metrics, "cv": cv_summary},
        "benchmark_summary": benchmark["summary"] if benchmark else None,
        "metadata": meta,
    }
    meta["training_seconds"] = time.perf_counter() - t0
    log.info("Bundle trained in %.1fs: test AUC %.4f, Brier %.4f, threshold %.3f",
             meta["training_seconds"], test_metrics["auc"], test_metrics["brier"], t)
    return bundle
