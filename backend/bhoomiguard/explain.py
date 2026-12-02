"""SHAP explanations grouped back to the 14 original features.

Values are on the log-odds (margin) scale of the base model inside the
calibrated wrapper. Calibration is a monotone map of that margin, so the sign
and ranking of contributions carry over to the calibrated probability.
Unsupported model types raise instead of silently switching method.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .models import NamedMonotoneLGBM, original_feature

log = logging.getLogger(__name__)
TREE_TYPES = (GradientBoostingClassifier, RandomForestClassifier, DecisionTreeClassifier,
              HistGradientBoostingClassifier)


class ExplainerError(RuntimeError):
    """Raised when SHAP cannot explain the configured model."""


def base_pipeline(model) -> Pipeline:
    """Return the fitted (preprocessing + classifier) pipeline inside a calibrated model."""
    if isinstance(model, CalibratedClassifierCV):
        if len(model.calibrated_classifiers_) != 1:
            raise ExplainerError("Expected ensemble=False calibration (single base model)")
        return model.calibrated_classifiers_[0].estimator
    if isinstance(model, Pipeline):
        return model
    raise ExplainerError(f"Cannot locate base pipeline in {type(model).__name__}")


class ShapExplainer:
    """Grouped SHAP values for a fitted calibrated or plain pipeline."""

    def __init__(self, model, background: pd.DataFrame) -> None:
        pipe = base_pipeline(model)
        self.prep = pipe.named_steps["prep"]
        clf = pipe.named_steps["clf"]
        inner = clf.model_ if isinstance(clf, NamedMonotoneLGBM) else clf
        zb = self.prep.transform(background)
        self.columns = list(zb.columns)
        self.groups = [original_feature(c) for c in self.columns]
        try:
            if isinstance(inner, LogisticRegression):
                self.kind = "linear"
                self._exp = shap.LinearExplainer(inner, shap.maskers.Independent(zb, max_samples=len(zb)))
            elif isinstance(inner, TREE_TYPES) or type(inner).__name__ in ("LGBMClassifier", "XGBClassifier"):
                self.kind = "tree"
                self._exp = shap.TreeExplainer(inner, feature_perturbation="tree_path_dependent")
            else:
                raise ExplainerError(f"No SHAP explainer configured for {type(inner).__name__}")
        except ExplainerError:
            raise
        except Exception as exc:  # pragma: no cover - surfaced loudly
            raise ExplainerError(f"SHAP failed to initialise for {type(inner).__name__}: {exc}") from exc
        self._inner = inner

    def _raw(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        z = self.prep.transform(X[C.FEATURES] if set(C.FEATURES) <= set(X.columns) else X)
        vals = self._exp.shap_values(z)
        base = self._exp.expected_value
        if isinstance(vals, list):  # older multi-output format: take positive class
            vals = vals[1]
            base = base[1]
        vals = np.asarray(vals)
        if vals.ndim == 3:  # (n, features, classes)
            vals = vals[:, :, 1]
            base = np.asarray(base).ravel()[1]
        base = float(np.asarray(base).ravel()[-1])
        return vals, base

    def explain(self, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """SHAP values summed per original feature (n x features) and the base value."""
        vals, base = self._raw(X)
        df = pd.DataFrame(vals, columns=self.columns)
        grouped = df.T.groupby(self.groups, sort=False).sum().T
        ordered = [f for f in C.FEATURES if f in grouped.columns]
        return grouped[ordered].reset_index(drop=True), base

    def top_factors(self, row: pd.DataFrame, k: int = 6) -> list[dict]:
        """Largest absolute contributions for one project, with direction labels."""
        grouped, _ = self.explain(row)
        s = grouped.iloc[0]
        order = s.abs().sort_values(ascending=False).index[:k]
        rec = row.iloc[0]
        return [
            {
                "feature": f, "label": C.LABELS[f], "value": _jsonable(rec[f]),
                "shap": float(s[f]),
                "direction": "increases risk" if s[f] > 0 else "decreases risk",
                "actionable": f in C.ACTIONABLE,
            }
            for f in order
        ]


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v
