"""Evaluation metrics: discrimination, calibration, threshold metrics, net benefit."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

ECE_BINS = 10


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Expected calibration error with equal-width bins, weighted by bin count."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = ECE_BINS) -> list[dict]:
    """Per-bin mean prediction, observed frequency and count (reliability diagram data)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = ids == b
        rows.append({
            "bin": b, "lower": float(edges[b]), "upper": float(edges[b + 1]),
            "count": int(m.sum()),
            "mean_predicted": float(p[m].mean()) if m.any() else None,
            "observed_rate": float(y[m].mean()) if m.any() else None,
        })
    return rows


def f_beta(y: np.ndarray, pred: np.ndarray, beta: float) -> float:
    """F-beta score from hard predictions (0 when undefined)."""
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    b2 = beta * beta
    denom = (1 + b2) * tp + b2 * fn + fp
    return float((1 + b2) * tp / denom) if denom > 0 else 0.0


def best_fbeta_threshold(y: np.ndarray, p: np.ndarray, beta: float) -> float:
    """Threshold maximising F-beta on (y, p); used on validation data only."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    b2 = beta * beta
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where((b2 * prec + rec) > 0, (1 + b2) * prec * rec / (b2 * prec + rec), 0.0)
    if len(thr) == 0:
        return 0.5
    return float(thr[int(np.nanargmax(f))])


def threshold_free(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """AUC, PR-AUC, Brier and ECE."""
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p),
    }


def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> dict[str, float]:
    """Confusion-matrix metrics for the rule ``p >= t``."""
    pred = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n = len(y)
    return {
        "threshold": float(t),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "accuracy": float((tp + tn) / n),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": f_beta(np.asarray(y), pred, 1.0),
        "f2": f_beta(np.asarray(y), pred, 2.0),
        "flag_rate": float(pred.mean()),
    }


def net_benefit(y: np.ndarray, p: np.ndarray, t: float) -> float:
    """Decision-curve net benefit of treating ``p >= t`` (Vickers & Elkin)."""
    y = np.asarray(y)
    pred = np.asarray(p) >= t
    n = len(y)
    tp = np.sum(pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    return float(tp / n - fp / n * (t / (1 - t)))


def net_benefit_all(y: np.ndarray, t: float) -> float:
    """Net benefit of flagging every project."""
    prev = float(np.mean(y))
    return float(prev - (1 - prev) * (t / (1 - t)))
