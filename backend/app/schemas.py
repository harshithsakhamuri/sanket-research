"""Pydantic request/response models."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    username: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(default="", max_length=128)
    role: Literal["admin", "officer", "viewer"]


class UserUpdate(BaseModel):
    role: Literal["admin", "officer", "viewer"] | None = None
    is_active: bool | None = None
    full_name: str | None = Field(default=None, max_length=128)


class PasswordChange(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=128)


class ProjectIn(BaseModel):
    """Raw project inputs. Derived fields are always recomputed server-side."""

    model_config = ConfigDict(extra="ignore")
    project_id: str = Field(default="", max_length=64)
    district: str = Field(min_length=1, max_length=64)
    current_stage: str = Field(min_length=1, max_length=32)
    total_land_parcels: int = Field(gt=0, le=1_000_000)
    acquired_land_parcels: int = Field(ge=0, le=1_000_000)
    total_landowners: int = Field(ge=0, le=10_000_000)
    compensation_pending: int = Field(ge=0, le=10_000_000)
    legal_cases: int = Field(ge=0, le=100_000)
    documents_pending: int = Field(ge=0, le=100_000)
    approval_pending_days: int = Field(ge=0, le=36_500)
    objections_count: int = Field(ge=0, le=1_000_000)
    survey_completed_percent: float = Field(ge=0, le=100)
    previous_delay_days: int = Field(ge=0, le=36_500)

    @model_validator(mode="after")
    def _logic(self) -> "ProjectIn":
        if self.acquired_land_parcels > self.total_land_parcels:
            raise ValueError("acquired_land_parcels cannot exceed total_land_parcels")
        self.survey_completed_percent = round(self.survey_completed_percent, 1)
        return self


class PredictIn(ProjectIn):
    cost_ratio: float | None = Field(default=None, gt=0, le=100)
    safety_margin: float | None = Field(default=None, ge=0, le=0.5)


class WhatIfIn(ProjectIn):
    cost_ratio: float | None = Field(default=None, gt=0, le=100)


class OutcomeIn(BaseModel):
    outcome: Literal["Yes", "No"]
    notes: str = Field(default="", max_length=2000)


class SettingsIn(BaseModel):
    default_cost_ratio: float | None = Field(default=None, gt=0, le=100)
    default_capacity: int | None = Field(default=None, ge=1, le=100_000)
    safety_margin: float | None = Field(default=None, ge=0, le=0.5)


class PrioritiseIn(BaseModel):
    capacity: int = Field(ge=1, le=100_000)
    effort_budget: float | None = Field(default=None, ge=0)
    batch_id: int | None = None


class RetrainIn(BaseModel):
    include_feedback: bool = True
    activate: bool = True


class PredictionSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    username: str
    project_id: str
    district: str
    current_stage: str
    model_version: int
    batch_id: int | None
    probability: float
    risk_tier: str
    flagged: bool
    threshold: float
    cost_ratio: float
    conformal_label: str
    outcome: str | None


class PredictionDetail(PredictionSummary):
    inputs: dict[str, Any]
    top_factors: list | None
    recourse: dict | None
    rule_advice: dict | None
    stability: dict | None
    warnings: list | None
    outcome_notes: str
    outcome_recorded_at: datetime | None
    outcome_recorded_by: str | None
