"""Target and leakage-safe features for the PAIMANA October 2026 study.

The report prints, per ongoing project, the original completion date (Original/Target
DoC) and, when the schedule was revised, a revised completion date; there is no
"anticipated" date as in June 2024. Every listed project was still ongoing in October 2026.

Target (exact):
    expected_completion = revised_completion if printed, else original_completion
    effective_completion = max(expected_completion, REPORT_MONTH)
        (a project still ongoing after its expected month cannot finish before the report month)
    time_overrun_months = effective_completion - original_completion  (whole months)
    delayed = 1 if time_overrun_months > 0 else 0
So a project past its original deadline with no revised date is delayed (never "on time"),
and its overrun is a lower bound (``overrun_lower_bound`` = 1).

Projects with no printed original completion would have no target; none in this report.
Features are the June 2024 sanction-time set; ``FORBIDDEN`` lists every field that is
only known after sanction or encodes the label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .parse import months_between

CSV_PATH_NAME = "mospi_projects_oct2026.csv"
REPORT_MONTH = "2026-10"
STATUS_DATE_TEXT = "October 2026"
TARGET_DEFINITION = ("expected_completion = revised_completion if printed else original_completion; "
                     "time_overrun_months = max(expected_completion, report month 2026-10) - original_completion "
                     "(whole months, MM/YYYY); delayed = 1 if time_overrun_months > 0 else 0")
LABEL_DATE = "status as reported in October 2026 (ongoing projects; not a final outcome)"

CATEGORICAL = ["agency", "sector", "state"]
NUMERIC = ["log_original_cost", "approval_year", "planned_duration_months", "is_north_east"]
SANCTION_FEATURES = CATEGORICAL + NUMERIC
STATUS_NUMERIC = ["expenditure_share", "physical_progress_pct"]
STATUS_AWARE_FEATURES = SANCTION_FEATURES + STATUS_NUMERIC

FORBIDDEN = {
    "revised_completion", "expected_completion", "effective_completion", "revised_cost_cr",
    "cost_overrun_cr", "cumulative_expenditure_cr", "expenditure_share", "physical_progress_pct",
    "time_overrun_months", "delayed", "due_by_report_date", "overrun_lower_bound", "revised_before_original",
    "start_date", "project_id", "project_code", "legacy_ocms_code", "pmgid", "serial_no", "project_name",
    "pdf_page", "printed_page",
}
STATUS_ALLOWED = set(STATUS_NUMERIC)

LABELS = {
    "agency": "Implementing agency", "sector": "Sector", "state": "State",
    "log_original_cost": "log original cost", "approval_year": "Approval year",
    "planned_duration_months": "Planned duration (months)", "is_north_east": "North-East region",
    "expenditure_share": "Cum. expenditure / original cost", "physical_progress_pct": "Physical progress %",
}


#: LightGBM rejects these characters in feature names, and one-hot column names embed the
#: category text, so category labels get a character-for-character substitute. The CSV
#: keeps the printed text; only the in-memory label changes. The map merges exactly two pairs
#: of agency names that differ only in bracket style ("... Limited [HPCL]" / "... Limited (HPCL)",
#: and the same for CPCL), i.e. the same agency printed two ways; nothing else merges.
_SAFE = str.maketrans({"[": "(", "]": ")", "{": "(", "}": ")", ",": ";", ":": "-", '"': "'"})


def safe_label(s: str) -> str:
    return str(s).translate(_SAFE)


def csv_path():
    from .common import STUDIES
    return STUDIES["oct2026"].csv_path


def load(path=None) -> pd.DataFrame:
    """Load the extracted CSV and derive target and features (no rows altered or dropped)."""
    df = pd.read_csv(path or csv_path(), dtype={"project_code": str, "legacy_ocms_code": str, "pmgid": str})
    df["project_id"] = df["project_code"]
    df["expected_completion"] = df["revised_completion"].fillna(df["original_completion"])
    df["effective_completion"] = [max(e, REPORT_MONTH) for e in df["expected_completion"]]
    df["time_overrun_months"] = [months_between(a, b) for a, b in zip(df["original_completion"],
                                                                      df["effective_completion"])]
    df["overrun_lower_bound"] = (df["expected_completion"] < REPORT_MONTH).astype(int)
    df["revised_before_original"] = (df["revised_completion"] < df["original_completion"]).astype(int)
    df["planned_duration_months"] = [months_between(a, b) for a, b in
                                     zip(df["date_of_approval"], df["original_completion"])]
    df["approval_year"] = df["date_of_approval"].str.slice(0, 4).astype(float)
    df["log_original_cost"] = np.log(df["original_cost_cr"])
    df["expenditure_share"] = df["cumulative_expenditure_cr"] / df["original_cost_cr"]
    df["due_by_report_date"] = (df["original_completion"] <= REPORT_MONTH).where(df["original_completion"].notna())
    df["delayed"] = np.where(df["time_overrun_months"].isna(), np.nan,
                             (df["time_overrun_months"] > 0).astype(float))
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).map(safe_label)
    return df


def modelling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a defined target (original completion printed)."""
    return df[df["delayed"].notna()].reset_index(drop=True)


def exclusion_counts(df_all: pd.DataFrame) -> dict:
    return {"excluded_missing_original_completion": int(df_all["original_completion"].isna().sum())}


def profile_extra(df_all: pd.DataFrame, m: pd.DataFrame) -> dict:
    nr = m["revised_completion"].isna()
    past = m["original_completion"] < REPORT_MONTH
    due = m["due_by_report_date"].astype(bool)
    return {
        "report_month": REPORT_MONTH,
        "n_revised_completion_printed": int((~nr).sum()),
        "n_no_revised_completion": int(nr.sum()),
        "n_no_revised_and_original_passed": int((nr & past).sum()),
        "n_revised_before_original": int(m["revised_before_original"].sum()),
        "n_overrun_lower_bound": int(m["overrun_lower_bound"].sum()),
        "n_due_by_report_date": int(due.sum()),
        "delay_rate_due_by_report_date": float(m.loc[due, "delayed"].mean()) if due.any() else None,
    }


def features(df: pd.DataFrame, columns: list[str], status_aware: bool = False) -> pd.DataFrame:
    allowed_forbidden = STATUS_ALLOWED if status_aware else set()
    bad = (set(columns) & FORBIDDEN) - allowed_forbidden
    if bad:
        raise ValueError(f"Leaking feature columns requested: {sorted(bad)}")
    return df[columns].copy()


def target(df: pd.DataFrame) -> np.ndarray:
    return df["delayed"].astype(int).to_numpy()
