"""Loading, validating, hashing and splitting the single dataset."""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

log = logging.getLogger(__name__)

#: |stored - recomputed| tolerance for land_pending_percent (stored with 2 decimals).
PERCENT_TOLERANCE = 0.011


class DatasetError(RuntimeError):
    """Raised when the dataset is missing or does not match the declared schema."""


def sha256_file(path: Path | str) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """Load the CSV, verify its schema and identities, and return it unchanged.

    Raises:
        DatasetError: if the file is missing, columns differ from the declared
            schema, or the target is not binary Yes/No.
    """
    p = Path(path) if path is not None else C.DATA_PATH
    if not p.is_file():
        raise DatasetError(
            f"Dataset not found at '{p}'. Expected Data/land_acquisition_delay_dataset_10000.csv "
            "(case-sensitive folder 'Data')."
        )
    df = pd.read_csv(p)
    missing = [c for c in C.EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in C.EXPECTED_COLUMNS]
    if missing or extra:
        raise DatasetError(f"Schema mismatch. Missing: {missing}; unexpected: {extra}")
    labels = set(df[C.TARGET].unique())
    if not labels <= {C.POSITIVE_LABEL, C.NEGATIVE_LABEL}:
        raise DatasetError(f"Target must be Yes/No, found {sorted(labels)}")
    for col in C.CATEGORICAL:
        df[col] = df[col].astype(str)
    log.info("Loaded %d rows x %d columns from %s", len(df), df.shape[1], p)
    return df


@lru_cache(maxsize=1)
def dataset_sha256() -> str:
    """SHA-256 of the canonical dataset file."""
    return sha256_file(C.DATA_PATH)


def target(df: pd.DataFrame) -> np.ndarray:
    """Binary target vector (1 = delayed)."""
    return (df[C.TARGET] == C.POSITIVE_LABEL).astype(int).to_numpy()


def features(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Feature frame; never contains the id or the target."""
    cols = columns or C.FEATURES
    bad = {C.ID_COL, C.TARGET} & set(cols)
    if bad:
        raise ValueError(f"Forbidden feature columns: {sorted(bad)}")
    return df[cols].copy()


def recompute_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with pending parcels and land-pending % recomputed from counts."""
    out = df.copy()
    total = out["total_land_parcels"].astype(float)
    pending = (out["total_land_parcels"] - out["acquired_land_parcels"]).clip(lower=0)
    out["pending_land_parcels"] = pending.astype(int)
    out["land_pending_percent"] = np.where(total > 0, np.round(pending / total * 100.0, 2), 0.0)
    return out


def identity_violations(df: pd.DataFrame) -> dict[str, int]:
    """Count rows violating the derived-field identities and logical bounds."""
    pending = df["total_land_parcels"] - df["acquired_land_parcels"]
    pct = np.round(pending / df["total_land_parcels"].replace(0, np.nan) * 100.0, 2)
    return {
        "acquired_gt_total": int((df["acquired_land_parcels"] > df["total_land_parcels"]).sum()),
        "pending_identity": int((pending != df["pending_land_parcels"]).sum()),
        "percent_identity": int(((pct - df["land_pending_percent"]).abs() > PERCENT_TOLERANCE).sum()),
        "survey_out_of_range": int(
            ((df["survey_completed_percent"] < 0) | (df["survey_completed_percent"] > 100)).sum()
        ),
        "land_percent_out_of_range": int(
            ((df["land_pending_percent"] < 0) | (df["land_pending_percent"] > 100)).sum()
        ),
        "negative_counts": int((df[C.INTEGER_COLUMNS] < 0).any(axis=1).sum()),
        "compensation_gt_landowners": int(
            (df["compensation_pending"] > df["total_landowners"]).sum()
        ),
    }


@dataclass(frozen=True)
class Split:
    """Index arrays of the stratified 60/20/20 split."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def split_indices(df: pd.DataFrame, seed: int = C.SEED) -> Split:
    """Stratified train/validation/test split with a fixed seed."""
    y = target(df)
    idx = np.arange(len(df))
    tr_frac, va_frac, te_frac = C.SPLIT
    tr, rest = train_test_split(idx, test_size=va_frac + te_frac, stratify=y, random_state=seed)
    va, te = train_test_split(
        rest, test_size=te_frac / (va_frac + te_frac), stratify=y[rest], random_state=seed
    )
    return Split(np.sort(tr), np.sort(va), np.sort(te))


def mad(series: pd.Series) -> float:
    """Median absolute deviation (unscaled). Raises if zero (no silent fallback)."""
    x = series.astype(float).to_numpy()
    value = float(np.median(np.abs(x - np.median(x))))
    if value <= 0:
        raise ValueError(f"MAD of '{series.name}' is zero; effort cost undefined")
    return value
