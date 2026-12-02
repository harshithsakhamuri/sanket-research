"""The legacy rule-based advice (8 threshold rules) used as an audit baseline.

Thresholds are the training-split quartiles used by the previous system:
upper quartile for backlog-type indicators, lower quartile for survey progress.
Two operationalisations are audited:

* ``rule_minimum`` - each fired rule on an actionable feature is satisfied
  with the smallest feasible change (value moved just past its threshold);
* ``rule_full`` - each fired rule's backlog is fully cleared.

The previous-delay rule fires on an immutable field: its advice
("tighten monitoring") changes no model input, so it contributes no change.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config as C
from .data import recompute_derived

RULES: list[str] = [
    "legal_cases", "approval_pending_days", "compensation_ratio", "documents_pending",
    "objections_count", "land_pending_percent", "previous_delay_days", "survey_completed_percent",
]
RULE_TEXT: dict[str, str] = {
    "legal_cases": "Prioritise legal case resolution",
    "approval_pending_days": "Escalate pending approvals",
    "compensation_ratio": "Accelerate compensation processing",
    "documents_pending": "Complete missing documentation",
    "objections_count": "Hold stakeholder grievance sessions",
    "land_pending_percent": "Run an intensive land acquisition drive",
    "previous_delay_days": "Implement proactive monitoring (no model input changes)",
    "survey_completed_percent": "Expedite the land survey",
}


def fit_thresholds(train: pd.DataFrame) -> dict[str, float]:
    """Quartile thresholds learned on the training split only."""
    ratio = train["compensation_pending"] / train["total_landowners"].clip(lower=1)
    return {
        "legal_cases": float(train["legal_cases"].quantile(0.75)),
        "approval_pending_days": float(train["approval_pending_days"].quantile(0.75)),
        "compensation_ratio": float(ratio.quantile(0.75)),
        "documents_pending": float(train["documents_pending"].quantile(0.75)),
        "objections_count": float(train["objections_count"].quantile(0.75)),
        "land_pending_percent": float(train["land_pending_percent"].quantile(0.75)),
        "previous_delay_days": float(train["previous_delay_days"].quantile(0.75)),
        "survey_completed_percent": float(train["survey_completed_percent"].quantile(0.25)),
    }


def fired(x: dict, thr: dict[str, float]) -> list[str]:
    """Names of the rules that fire for one project."""
    out = []
    owners = max(int(x["total_landowners"]), 1)
    for r in RULES:
        if r == "compensation_ratio":
            hit = x["compensation_pending"] > 0 and x["compensation_pending"] / owners >= thr[r]
        elif r == "survey_completed_percent":
            hit = x[r] <= thr[r]
        else:
            hit = x[r] > 0 and x[r] >= thr[r]
        if hit:
            out.append(r)
    return out


def _below(threshold: float) -> int:
    """Largest integer strictly below a threshold."""
    return int(math.ceil(threshold) - 1)


def rule_minimum(x: dict, thr: dict[str, float]) -> dict:
    """Smallest feasible change that stops every fired actionable rule from firing."""
    new = dict(x)
    for r in fired(x, thr):
        if r in ("legal_cases", "approval_pending_days", "documents_pending", "objections_count"):
            new[r] = max(0, min(int(x[r]), _below(thr[r])))
        elif r == "compensation_ratio":
            owners = max(int(x["total_landowners"]), 1)
            new["compensation_pending"] = max(0, min(int(x["compensation_pending"]), _below(thr[r] * owners)))
        elif r == "survey_completed_percent":
            new[r] = min(C.SURVEY_MAX, max(float(x[r]), math.floor(thr[r] * 10) / 10 + 0.1))
            new[r] = round(new[r], 1)
        elif r == "land_pending_percent":
            total = int(x["total_land_parcels"])
            acq = int(x["acquired_land_parcels"])
            # smallest acquired count whose recomputed land-pending % falls below the threshold
            target_pending = math.ceil(thr[r] * total / 100.0) - 1
            cand = max(acq, total - max(target_pending, 0))
            while cand <= total and round((total - cand) / total * 100.0, 2) >= thr[r]:
                cand += 1
            new["acquired_land_parcels"] = min(cand, total)
        # previous_delay_days: immutable -> no model input changes
    return _finish(new)


def rule_full(x: dict, thr: dict[str, float]) -> dict:
    """Fully clear the backlog behind every fired actionable rule."""
    new = dict(x)
    for r in fired(x, thr):
        if r in ("legal_cases", "approval_pending_days", "documents_pending", "objections_count"):
            new[r] = 0
        elif r == "compensation_ratio":
            new["compensation_pending"] = 0
        elif r == "survey_completed_percent":
            new[r] = C.SURVEY_MAX
        elif r == "land_pending_percent":
            new["acquired_land_parcels"] = int(x["total_land_parcels"])
    return _finish(new)


def _finish(new: dict) -> dict:
    df = recompute_derived(pd.DataFrame([new]))
    rec = df.iloc[0].to_dict()
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in rec.items()}


def describe(x: dict, thr: dict[str, float]) -> list[dict]:
    """Human-readable fired rules (for the API and PDF)."""
    return [{"rule": r, "advice": RULE_TEXT[r], "threshold": thr[r],
             "actionable": r != "previous_delay_days"} for r in fired(x, thr)]
