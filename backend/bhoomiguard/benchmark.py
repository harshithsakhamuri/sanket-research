"""Repeated stratified 5x3 cross-validation benchmark and CV-based model selection.

Inside every outer fold the training part is split 80/20: models are fitted on
the 80 % and F1/F2 thresholds are tuned on the 20 %, mirroring the production
train/validation protocol, so no test fold ever influences a threshold.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from . import config as C
from .data import dataset_sha256, features, target
from .metrics import at_threshold, best_fbeta_threshold, threshold_free
from .models import BENCHMARK_MODELS, MODEL_LABELS, make_pipeline
from .stats import nadeau_bengio

log = logging.getLogger(__name__)
METRICS = ["auc", "pr_auc", "f1", "f2", "brier", "ece"]
SELECTION_RULE = "highest mean ROC-AUC over repeated stratified 5x3 CV"


def cv_folds(y: np.ndarray, seed: int = C.SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """The fixed repeated stratified folds shared by every CV experiment."""
    rskf = RepeatedStratifiedKFold(n_splits=C.CV_FOLDS, n_repeats=C.CV_REPEATS, random_state=seed)
    return list(rskf.split(np.zeros(len(y)), y))


def evaluate_fold(
    name: str, fold: int, X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, te: np.ndarray,
    seed: int, feature_list: list[str] | None = None,
) -> dict:
    """Fit on the inner-train part of a fold, tune thresholds on inner-val, score the test fold."""
    inner_tr, inner_va = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=seed + fold)
    model = make_pipeline(name, seed, feature_list)
    t0 = time.perf_counter()
    model.fit(X.iloc[inner_tr], y[inner_tr])
    fit_s = time.perf_counter() - t0
    p_va = model.predict_proba(X.iloc[inner_va])[:, 1]
    p_te = model.predict_proba(X.iloc[te])[:, 1]
    rec = {"model": name, "fold": fold, "n_train": int(len(tr)), "n_test": int(len(te)), "fit_seconds": fit_s}
    rec.update(threshold_free(y[te], p_te))
    rec["f1"] = at_threshold(y[te], p_te, best_fbeta_threshold(y[inner_va], p_va, 1.0))["f1"]
    rec["f2"] = at_threshold(y[te], p_te, best_fbeta_threshold(y[inner_va], p_va, 2.0))["f2"]
    return rec


def run_cv(
    df: pd.DataFrame, models: list[str], seed: int = C.SEED, n_jobs: int = -1,
    feature_list: list[str] | None = None,
) -> pd.DataFrame:
    """Per-fold metrics for each model key on the shared folds."""
    X = features(df, feature_list)
    y = target(df)
    folds = cv_folds(y, seed)
    recs = Parallel(n_jobs=n_jobs)(
        delayed(evaluate_fold)(m, i, X, y, tr, te, seed, feature_list)
        for m in models for i, (tr, te) in enumerate(folds)
    )
    return pd.DataFrame(recs)


def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric per model."""
    agg = per_fold.groupby("model")[METRICS + ["fit_seconds"]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.reset_index()
    agg["label"] = agg["model"].map(MODEL_LABELS)
    return agg.sort_values("auc_mean", ascending=False).reset_index(drop=True)


def pairwise_tests(per_fold: pd.DataFrame, reference: str, metrics: list[str] | None = None) -> list[dict]:
    """Nadeau-Bengio corrected t-tests of the reference model vs every other model."""
    out = []
    n_train = int(per_fold["n_train"].iloc[0])
    n_test = int(per_fold["n_test"].iloc[0])
    ref = per_fold[per_fold.model == reference].sort_values("fold")
    for other in per_fold.model.unique():
        if other == reference:
            continue
        o = per_fold[per_fold.model == other].sort_values("fold")
        for metric in metrics or ["auc", "brier"]:
            res = nadeau_bengio(ref[metric].to_numpy() - o[metric].to_numpy(), n_train, n_test)
            out.append({"reference": reference, "other": other, "metric": metric, **res})
    return out


def run_benchmark(df: pd.DataFrame, seed: int = C.SEED, n_jobs: int = -1) -> dict:
    """Full benchmark: per-fold table, summary, CV-based selection and significance tests."""
    t0 = time.perf_counter()
    per_fold = run_cv(df, BENCHMARK_MODELS, seed, n_jobs)
    summary = summarise(per_fold)
    selected = str(summary.iloc[0]["model"])
    tests = pairwise_tests(per_fold, selected)
    log.info("Benchmark done in %.1fs; selected %s", time.perf_counter() - t0, selected)
    return {
        "seed": seed, "n_splits": C.CV_FOLDS, "n_repeats": C.CV_REPEATS,
        "data_sha256": dataset_sha256(),
        "selection_rule": SELECTION_RULE, "selected_model": selected,
        "summary": summary.to_dict(orient="records"),
        "per_fold": per_fold.to_dict(orient="records"),
        "nadeau_bengio": tests,
        "runtime_seconds": time.perf_counter() - t0,
    }


def load_or_run_benchmark(path: Path, df: pd.DataFrame, n_jobs: int = -1) -> dict:
    """Reuse a saved benchmark only if it was produced from the same CSV; otherwise rerun it."""
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved.get("data_sha256") == dataset_sha256() and saved.get("seed") == C.SEED:
            log.info("Using saved CV benchmark %s", path)
            return saved
        log.warning("Saved benchmark %s is stale (hash/seed mismatch); re-running", path)
    res = run_benchmark(df, n_jobs=n_jobs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    return res
