"""June 2024 under the October 2026 label rule: a sensitivity analysis for the cross-edition label.

The June 2024 study (:mod:`dataset`) labels a project delayed if its anticipated completion month is
later than its original one. The October 2026 study (:mod:`dataset_oct2026`) measures the overrun to
max(expected month, report month), because a project still listed as ongoing cannot finish before the
report month, so a project past its original deadline is never "on time". This module applies that
October rule to the June 2024 list:

    expected_completion  = anticipated_completion   (the June report's current expected month)
    effective_completion = max(expected_completion, REPORT_MONTH = 2024-06)
    time_overrun_months  = effective_completion - original_completion   (whole months)
    delayed = 1 if time_overrun_months > 0 else 0

The anticipated month plays the role of October's "revised if printed, else original": it is the latest
expected month that the June report prints for every project. Only past-deadline projects whose anticipated
month lies before the report month change label; projects not yet due keep their June label (checked in
tests/test_mospi_sensitivity.py). Features, forbidden fields and the modelling frame (original and
anticipated month printed) are those of June 2024. The June 2024 results in results/mospi are not changed;
this study writes to results/mospi/june2024_unified_label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import *  # noqa: F401,F403  (same features, labels and leakage rules as June 2024)
from .dataset import FORBIDDEN as _FORBIDDEN
from .dataset import REPORT_MONTH, STATUS_ALLOWED, exclusion_counts  # noqa: F401
from .dataset import load as _load
from .parse import months_between

TARGET_DEFINITION = ("October 2026 rule on the June 2024 list: expected_completion = anticipated_completion; "
                     "time_overrun_months = max(expected_completion, report month 2024-06) - original_completion "
                     "(whole months, MM/YYYY); delayed = 1 if time_overrun_months > 0 else 0")
LABEL_DATE = ("status as reported at 30 June 2024, labelled with the October 2026 rule (ongoing projects; "
              "not a final outcome)")
FORBIDDEN = _FORBIDDEN | {"expected_completion", "effective_completion", "overrun_lower_bound",
                          "june_rule_delayed"}


def load(path=None) -> pd.DataFrame:
    """The June 2024 CSV with the October 2026 label rule (no rows altered or dropped)."""
    df = _load(path) if path is not None else _load()
    df["june_rule_delayed"] = df["delayed"]           # diagnostic only (FORBIDDEN as a feature)
    exp = df["anticipated_completion"]
    df["expected_completion"] = exp
    df["effective_completion"] = [None if pd.isna(e) else max(e, REPORT_MONTH) for e in exp]
    df["time_overrun_months"] = [months_between(a, b) for a, b in
                                 zip(df["original_completion"], df["effective_completion"])]
    df["overrun_lower_bound"] = (exp.notna() & (exp.fillna("") < REPORT_MONTH)).astype(int)
    df["delayed"] = np.where(df["time_overrun_months"].isna(), np.nan,
                             (df["time_overrun_months"] > 0).astype(float))
    return df


def modelling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a defined target (original and anticipated completion both printed), as in June 2024."""
    return df[df["delayed"].notna()].reset_index(drop=True)


def features(df: pd.DataFrame, columns: list[str], status_aware: bool = False) -> pd.DataFrame:
    """Feature frame; raises if a leaking column (including this module's label columns) is requested."""
    allowed_forbidden = STATUS_ALLOWED if status_aware else set()
    bad = (set(columns) & FORBIDDEN) - allowed_forbidden
    if bad:
        raise ValueError(f"Leaking feature columns requested: {sorted(bad)}")
    return df[columns].copy()


def profile_extra(df_all: pd.DataFrame, m: pd.DataFrame) -> dict:
    due = m["due_by_report_date"].astype(bool)
    changed = m["delayed"] != m["june_rule_delayed"]
    return {
        "report_month": REPORT_MONTH,
        "n_overrun_lower_bound": int(m["overrun_lower_bound"].sum()),
        "n_due_by_report_date": int(due.sum()),
        "delay_rate_due_by_report_date": float(m.loc[due, "delayed"].mean()) if due.any() else None,
        "june_rule_delay_rate": float(m["june_rule_delayed"].mean()),
        "n_label_changed_vs_june_rule": int(changed.sum()),
        "n_label_changed_not_yet_due": int((changed & ~due).sum()),
    }
