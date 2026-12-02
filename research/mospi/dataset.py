"""Target definition and leakage-safe feature sets for the MoSPI study.

Target (exact):
    time_overrun_months = anticipated_completion - original_completion, in whole months
                          (both are MM/YYYY in the report);
    delayed = 1 if time_overrun_months > 0 else 0.
Projects with a blank original or anticipated completion date have no defined target
and are excluded from modelling (counted in results/mospi/dataset_profile.json).
The label is the status reported at 30 June 2024; it is not a final outcome.

Features: only information known at sanction/approval (``SANCTION_FEATURES``).
Fields that reveal the delay are listed in ``FORBIDDEN`` and rejected by
:func:`features`. ``STATUS_AWARE_FEATURES`` adds expenditure share and physical
progress for a clearly separated status-aware variant; these are reported
as of 30 June 2024, not known at sanction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import CSV_PATH
from .parse import months_between

#: Report reference month: Table 7 is "Ongoing Projects as of 30th June 2024".
REPORT_MONTH = "2024-06"
STATUS_DATE_TEXT = "30 June 2024"
TARGET_DEFINITION = ("time_overrun_months = anticipated_completion - original_completion (whole months, "
                     "MM/YYYY); delayed = 1 if time_overrun_months > 0 else 0")
LABEL_DATE = "status as reported at 30 June 2024 (ongoing projects; not a final outcome)"


def exclusion_counts(df_all: pd.DataFrame) -> dict:
    """Why rows have no target (written into dataset_profile.json)."""
    return {
        "excluded_missing_original_completion": int(df_all["original_completion"].isna().sum()),
        "excluded_missing_anticipated_completion": int(df_all["anticipated_completion"].isna().sum()),
        "excluded_missing_both": int((df_all["original_completion"].isna()
                                      & df_all["anticipated_completion"].isna()).sum()),
    }


def profile_extra(df_all: pd.DataFrame, m: pd.DataFrame) -> dict:
    """Study-specific additions to dataset_profile.json (none for June 2024)."""
    return {}

CATEGORICAL = ["agency", "sector", "state"]
NUMERIC = ["log_original_cost", "approval_year", "planned_duration_months", "is_north_east"]
SANCTION_FEATURES = CATEGORICAL + NUMERIC
STATUS_NUMERIC = ["expenditure_share", "physical_progress_pct"]
STATUS_AWARE_FEATURES = SANCTION_FEATURES + STATUS_NUMERIC

#: Columns that encode (or are only known after) the delay. Never allowed as sanction-time features.
FORBIDDEN = {
    "revised_completion", "anticipated_completion", "revised_cost_cr", "anticipated_cost_cr",
    "cost_overrun_cr", "cost_overrun_pct", "cumulative_expenditure_cr", "expenditure_share",
    "physical_progress_pct", "time_overrun_months", "delayed", "due_by_report_date", "project_id", "serial_no",
    "project_name", "pdf_page", "printed_page",
}
#: In the status-aware variant only these two forbidden-at-sanction fields are admitted.
STATUS_ALLOWED = set(STATUS_NUMERIC)

LABELS = {
    "agency": "Implementing agency", "sector": "Sector (ministry)", "state": "State",
    "log_original_cost": "log original cost", "approval_year": "Approval year",
    "planned_duration_months": "Planned duration (months)", "is_north_east": "North-East region",
    "expenditure_share": "Cum. expenditure / original cost", "physical_progress_pct": "Physical progress %",
}


def load(path=CSV_PATH) -> pd.DataFrame:
    """Load the extracted CSV and derive target and features (no rows altered)."""
    df = pd.read_csv(path, dtype={"project_id": str})
    df["time_overrun_months"] = [months_between(a, b) for a, b in
                                 zip(df["original_completion"], df["anticipated_completion"])]
    df["planned_duration_months"] = [months_between(a, b) for a, b in
                                     zip(df["date_of_approval"], df["original_completion"])]
    df["approval_year"] = df["date_of_approval"].str.slice(0, 4).astype(float)
    df["log_original_cost"] = np.log(df["original_cost_cr"])
    # status-aware only: cumulative expenditure / original (sanctioned) cost
    df["expenditure_share"] = df["cumulative_expenditure_cr"] / df["original_cost_cr"]
    # diagnostic only (not a feature): original completion date already passed at the report date
    df["due_by_report_date"] = (df["original_completion"] <= REPORT_MONTH).where(df["original_completion"].notna())
    df["delayed"] = np.where(df["time_overrun_months"].isna(), np.nan, (df["time_overrun_months"] > 0).astype(float))
    for c in CATEGORICAL:
        df[c] = df[c].astype(str)
    return df


def modelling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a defined target (original and anticipated completion both printed)."""
    return df[df["delayed"].notna()].reset_index(drop=True)


def features(df: pd.DataFrame, columns: list[str], status_aware: bool = False) -> pd.DataFrame:
    """Feature frame; raises if a leaking column is requested."""
    allowed_forbidden = STATUS_ALLOWED if status_aware else set()
    bad = (set(columns) & FORBIDDEN) - allowed_forbidden
    if bad:
        raise ValueError(f"Leaking feature columns requested: {sorted(bad)}")
    return df[columns].copy()


def target(df: pd.DataFrame) -> np.ndarray:
    return df["delayed"].astype(int).to_numpy()
