"""Population stability index (PSI) between an uploaded batch and the training data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

EPS = 1e-4
PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def reference(train: pd.DataFrame, bins: int = 10) -> dict:
    """Decile bin edges and expected shares per feature from the training split."""
    ref: dict[str, dict] = {}
    for f in C.NUMERIC:
        x = train[f].astype(float).to_numpy()
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        inner = edges[1:-1]
        counts = np.bincount(np.digitize(x, inner, right=False), minlength=len(inner) + 1)
        ref[f] = {"type": "numeric", "edges": inner.tolist(), "expected": (counts / counts.sum()).tolist()}
    for f in C.CATEGORICAL:
        share = train[f].astype(str).value_counts(normalize=True)
        ref[f] = {"type": "categorical", "categories": share.index.tolist(), "expected": share.tolist()}
    return ref


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def level(value: float) -> str:
    if value >= PSI_SIGNIFICANT:
        return "significant"
    if value >= PSI_MODERATE:
        return "moderate"
    return "stable"


def compute(ref: dict, batch: pd.DataFrame) -> dict:
    """PSI per feature, its level, and warnings for moderate/significant shifts."""
    out: dict[str, dict] = {}
    for f, r in ref.items():
        if f not in batch.columns:
            continue
        if r["type"] == "numeric":
            x = batch[f].astype(float).to_numpy()
            counts = np.bincount(np.digitize(x, np.array(r["edges"]), right=False),
                                 minlength=len(r["edges"]) + 1)
            actual = counts / max(counts.sum(), 1)
            expected = np.array(r["expected"])
        else:
            cats = r["categories"]
            share = batch[f].astype(str).value_counts(normalize=True)
            actual = np.array([share.get(c, 0.0) for c in cats] + [float(share[~share.index.isin(cats)].sum())])
            expected = np.array(list(r["expected"]) + [0.0])
        v = _psi(expected, actual)
        out[f] = {"psi": v, "level": level(v)}
    warnings = [
        f"{C.LABELS[f]}: PSI {d['psi']:.3f} ({d['level']} shift vs training data)"
        for f, d in sorted(out.items(), key=lambda kv: -kv[1]["psi"]) if d["level"] != "stable"
    ]
    max_psi = max((d["psi"] for d in out.values()), default=0.0)
    return {"features": out, "max_psi": max_psi, "overall_level": level(max_psi),
            "warnings": warnings, "n_rows": int(len(batch)),
            "small_batch_note": "PSI is noisy for fewer than 100 rows" if len(batch) < 100 else None}
