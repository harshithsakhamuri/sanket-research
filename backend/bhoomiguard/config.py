"""Static configuration: paths, seeds and the feature schema.

The schema here is a *declaration*; :func:`bhoomiguard.data.load_dataset`
verifies it against the CSV and raises if the file disagrees.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
BACKEND_DIR: Path = PROJECT_ROOT / "backend"

#: The one and only dataset. Overridable via env for containers, never regenerated.
DATA_PATH: Path = Path(
    os.environ.get(
        "BHOOMI_DATA_PATH",
        str(PROJECT_ROOT / "Data" / "land_acquisition_delay_dataset_10000.csv"),
    )
)
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"

SEED: int = 42

#: The 10,000-record file is a synthetic benchmark of unknown generating process (Data/PROVENANCE.md).
DATA_KIND = "synthetic benchmark"
DATA_ORIGIN_NOTE = (
    "Synthetic benchmark: the 10,000 records were obtained from the public BhoomiGuard-AI repository; no original "
    "source, collection protocol or generating script is known (Data/PROVENANCE.md). Risks, advice and 'delays "
    "averted' computed from it show how the methods behave on artificial data and are not evidence about real "
    "projects. The prediction layer is validated separately on official MoSPI reports (Research evidence page).")

ID_COL = "project_id"
TARGET = "delay_status"
POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"

CATEGORICAL: list[str] = ["district", "current_stage"]
NUMERIC: list[str] = [
    "total_land_parcels",
    "acquired_land_parcels",
    "pending_land_parcels",
    "total_landowners",
    "compensation_pending",
    "legal_cases",
    "documents_pending",
    "approval_pending_days",
    "objections_count",
    "survey_completed_percent",
    "previous_delay_days",
    "land_pending_percent",
]
FEATURES: list[str] = CATEGORICAL + NUMERIC
EXPECTED_COLUMNS: list[str] = [ID_COL] + FEATURES + [TARGET]

#: Fields recomputed from parcel counts (never trusted from input).
DERIVED: list[str] = ["pending_land_parcels", "land_pending_percent"]

#: Actionable features and the only feasible direction of change
#: (+1 = may only increase, -1 = may only decrease).
ACTIONABLE: dict[str, int] = {
    "acquired_land_parcels": +1,
    "compensation_pending": -1,
    "legal_cases": -1,
    "documents_pending": -1,
    "objections_count": -1,
    "survey_completed_percent": +1,
    "approval_pending_days": -1,
}
IMMUTABLE: list[str] = [
    "district",
    "current_stage",
    "total_land_parcels",
    "total_landowners",
    "previous_delay_days",
]
#: Integer-valued numeric columns (survey and land % are 1- and 2-decimal floats).
INTEGER_COLUMNS: list[str] = [
    c for c in NUMERIC if c not in ("survey_completed_percent", "land_pending_percent")
]
SURVEY_MAX: float = 100.0

#: Monotone risk constraints (+1: risk never decreases as the value grows;
#: -1: risk never increases as the value grows).
MONOTONE: dict[str, int] = {
    "legal_cases": +1,
    "objections_count": +1,
    "compensation_pending": +1,
    "documents_pending": +1,
    "approval_pending_days": +1,
    "pending_land_parcels": +1,
    "land_pending_percent": +1,
    "survey_completed_percent": -1,
    "acquired_land_parcels": -1,
}

#: Human-readable labels used by the API, UI and figures.
LABELS: dict[str, str] = {
    "district": "District",
    "current_stage": "Current stage",
    "total_land_parcels": "Total land parcels",
    "acquired_land_parcels": "Acquired land parcels",
    "pending_land_parcels": "Pending land parcels",
    "total_landowners": "Total landowners",
    "compensation_pending": "Compensation pending",
    "legal_cases": "Legal cases",
    "documents_pending": "Documents pending",
    "approval_pending_days": "Approval pending days",
    "objections_count": "Objections",
    "survey_completed_percent": "Survey completed %",
    "previous_delay_days": "Previous delay days",
    "land_pending_percent": "Land pending %",
}

#: Split proportions (train / validation / test), stratified on the target.
SPLIT = (0.6, 0.2, 0.2)
CV_FOLDS = 5
CV_REPEATS = 3
CONFORMAL_ALPHA = 0.10
N_BOOTSTRAP = 10
#: Tier targets: Low tier must have <=10 % observed delay on validation,
#: Critical tier >= 90 %.
TIER_LOW_MAX_RATE = 0.10
TIER_CRITICAL_MIN_RATE = 0.90
TIER_MIN_COUNT = 30
DEFAULT_COST_RATIO = float(os.environ.get("BHOOMI_DEFAULT_COST_RATIO", "2.0"))
