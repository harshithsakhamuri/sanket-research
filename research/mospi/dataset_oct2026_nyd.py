"""October 2026, restricted to projects NOT yet due at the report date.

Same target and features as :mod:`dataset_oct2026`; the modelling frame keeps only projects
whose original completion month is after October 2026 (``due_by_report_date`` is False).
For those rows the label is not implied by the calendar: delayed = 1 only if the schedule
has already been revised beyond the original completion month. The selection uses the
original completion date and the report date, both known without looking at the outcome.
"""
from __future__ import annotations

import pandas as pd

from .dataset_oct2026 import *  # noqa: F401,F403  (same features, target, forbidden list)
from .dataset_oct2026 import REPORT_MONTH, exclusion_counts as _excl, load as _load
from .dataset_oct2026 import modelling_frame as _frame
from .dataset_oct2026 import profile_extra as _extra

LABEL_DATE = ("status as reported in October 2026, projects whose original completion month is after "
              "2026-10 only (ongoing; not a final outcome)")


def load(path=None) -> pd.DataFrame:
    return _load(path)


def modelling_frame(df: pd.DataFrame) -> pd.DataFrame:
    m = _frame(df)
    return m[~m["due_by_report_date"].astype(bool)].reset_index(drop=True)


def exclusion_counts(df_all: pd.DataFrame) -> dict:
    return {**_excl(df_all),
            "excluded_due_by_report_date": int(df_all["due_by_report_date"].fillna(False).astype(bool).sum())}


def profile_extra(df_all: pd.DataFrame, m: pd.DataFrame) -> dict:
    out = _extra(df_all, m)
    out["selection"] = f"original_completion > {REPORT_MONTH}"
    return out
