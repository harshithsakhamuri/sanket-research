"""Data quality report for the dataset and row-level validation for uploaded batches."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import PERCENT_TOLERANCE, identity_violations, recompute_derived, target
from .stats import chi2_homogeneity, rate_table

#: A stage with fewer rows than this share of the data triggers an imbalance warning.
STAGE_MIN_SHARE = 0.02


def dataset_report(df: pd.DataFrame, origin_note: str = "") -> dict:
    """Counts, missingness, duplicates, logical violations, balance and group rates."""
    y = target(df)
    stage_rates = rate_table(df, "current_stage", y)
    district_rates = rate_table(df, "district", y)
    warnings = []
    for r in stage_rates:
        share = r["n"] / len(df)
        if share < STAGE_MIN_SHARE:
            warnings.append(
                f"Stage '{r['current_stage']}' has only {r['n']} projects ({share:.2%}); its delay "
                f"rate ({r['rate']:.0%}, 95% CI {r['ci_low']:.0%}-{r['ci_high']:.0%}) is unreliable."
            )
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(df[C.FEATURES].duplicated().sum()),
        "duplicate_project_ids": int(df[C.ID_COL].duplicated().sum()) if C.ID_COL in df else None,
        "logical_violations": identity_violations(df),
        "class_balance": {"delayed": int(y.sum()), "not_delayed": int(len(y) - y.sum()),
                          "delay_rate": float(y.mean())},
        "per_stage": stage_rates,
        "per_district": district_rates,
        "stage_test": chi2_homogeneity(df, "current_stage", y),
        "district_test": chi2_homogeneity(df, "district", y),
        "n_districts": int(df["district"].nunique()),
        "stage_warnings": warnings,
        "numeric_summary": df[C.NUMERIC].describe().T.round(3).reset_index()
        .rename(columns={"index": "feature"}).to_dict(orient="records"),
        "data_origin_note": origin_note,
    }


def validate_batch(raw: pd.DataFrame, categories: dict[str, list[str]]) -> tuple[pd.DataFrame, dict]:
    """Validate an uploaded table row by row.

    Returns the clean rows (derived fields recomputed) and a report listing
    every rejected row with reasons. Never silently coerces bad values.
    """
    report: dict = {"n_rows": int(len(raw)), "missing_columns": [], "row_errors": [], "warnings": []}
    required = [c for c in C.FEATURES if c not in C.DERIVED]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        report["missing_columns"] = missing
        report["n_valid"] = 0
        report["n_invalid"] = int(len(raw))
        return raw.iloc[0:0], report
    df = raw.copy()
    errors: dict[int, list[str]] = {}

    def err(i: int, msg: str) -> None:
        errors.setdefault(int(i), []).append(msg)

    for c in C.NUMERIC:
        if c in C.DERIVED and c not in df.columns:
            continue
        num = pd.to_numeric(df[c], errors="coerce")
        for i in df.index[num.isna()]:
            err(i, f"{c}: missing or non-numeric value '{raw.at[i, c]}'")
        if c in C.INTEGER_COLUMNS:
            frac = num.notna() & (num != np.round(num))
            for i in df.index[frac]:
                err(i, f"{c}: must be a whole number (got {raw.at[i, c]})")
        df[c] = num
    for c in C.CATEGORICAL:
        vals = df[c].astype(str).str.strip()
        known = set(categories.get(c, []))
        for i in df.index[~vals.isin(known)]:
            err(i, f"{c}: unknown value '{raw.at[i, c]}'")
        df[c] = vals
    ok = ~df.index.isin(list(errors))
    sub = df[ok]
    for i in sub.index[(sub[C.INTEGER_COLUMNS] < 0).any(axis=1)]:
        err(i, "negative count")
    for i in sub.index[sub["total_land_parcels"] <= 0]:
        err(i, "total_land_parcels must be positive")
    for i in sub.index[sub["acquired_land_parcels"] > sub["total_land_parcels"]]:
        err(i, "acquired_land_parcels exceeds total_land_parcels")
    for i in sub.index[(sub["survey_completed_percent"] < 0) | (sub["survey_completed_percent"] > 100)]:
        err(i, "survey_completed_percent outside 0-100")
    for i in sub.index[sub["compensation_pending"] > sub["total_landowners"]]:
        report["warnings"].append(f"row {int(i) + 2}: compensation_pending exceeds total_landowners")
    valid = df[~df.index.isin(list(errors))].copy()
    recomputed = recompute_derived(valid)
    for c in C.DERIVED:
        if c in valid.columns:
            diff = (recomputed[c].astype(float) - valid[c].astype(float)).abs()
            tol = PERCENT_TOLERANCE if c == "land_pending_percent" else 0
            n_bad = int((diff > tol).sum())
            if n_bad:
                report["warnings"].append(f"{c}: {n_bad} row(s) disagreed with parcel counts and were recomputed")
    for c in C.INTEGER_COLUMNS:
        recomputed[c] = recomputed[c].astype(np.int64)
    report["row_errors"] = [{"row": i + 2, "errors": msgs} for i, msgs in sorted(errors.items())]
    report["n_valid"] = int(len(recomputed))
    report["n_invalid"] = int(len(errors))
    return recomputed, report
