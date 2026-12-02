"""Runtime wrapper around a trained bundle: everything the API needs per project."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import rules
from .conformal import SplitConformal
from .data import recompute_derived
from .decision import Tiers, cost_threshold
from .explain import ShapExplainer
from .recourse import RecourseConfig, RecourseEngine, deltas_from_counterfactual

log = logging.getLogger(__name__)
DISCLAIMER = ("All risks and effects are estimated by a model trained on a synthetic benchmark of unknown "
              "generating process. Following the recommended actions is expected to lower the model-estimated "
              "risk; it is not evidence that a real delay will be prevented.")
STABLE_SHARE = 0.9
MODERATE_SHARE = 0.6


def stability_badge(share: float | None) -> str | None:
    if share is None:
        return None
    if share >= STABLE_SHARE:
        return "stable"
    if share >= MODERATE_SHARE:
        return "moderate"
    return "fragile"


class ModelBundle:
    """Loaded production model with thresholds, conformal sets, SHAP and recourse."""

    def __init__(self, components: dict) -> None:
        self.c = components
        self.model = components["model"]
        self.tiers = Tiers(**components["tiers"])
        self.conformal = SplitConformal(**components["conformal"])
        self._explainer: ShapExplainer | None = None
        self._threshold_cache: dict[float, dict] = {}

    # ------------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.c, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "ModelBundle":
        if not Path(path).is_file():
            raise FileNotFoundError(f"Model bundle not found: {path}")
        return cls(joblib.load(path))

    # ---------------------------------------------------------------- basics
    @property
    def metadata(self) -> dict:
        return self.c["metadata"]

    @property
    def categories(self) -> dict[str, list[str]]:
        return self.c["categories"]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated delay probability for raw feature rows."""
        return self.model.predict_proba(X[C.FEATURES])[:, 1]

    def threshold(self, cost_ratio: float | None = None) -> dict:
        """Validation-tuned threshold for an officer-set cost ratio."""
        r = float(self.c["default_cost_ratio"] if cost_ratio is None else cost_ratio)
        if r not in self._threshold_cache:
            self._threshold_cache[r] = cost_threshold(self.c["val_y"], self.c["val_p"], r)
        return self._threshold_cache[r]

    @property
    def explainer(self) -> ShapExplainer:
        if self._explainer is None:
            self._explainer = ShapExplainer(self.model, self.c["shap_background"])
        return self._explainer

    def engine(self, margin: float = 0.0, weights: dict[str, float] | None = None) -> RecourseEngine:
        return RecourseEngine(lambda X: self.predict_proba(X), self.c["mad"],
                              RecourseConfig(margin=margin, weights=weights))

    @staticmethod
    def prepare(record: dict) -> dict:
        """Keep model features only and recompute derived fields from parcel counts."""
        row = {f: record[f] for f in C.FEATURES if f not in C.DERIVED}
        row["pending_land_parcels"] = 0
        row["land_pending_percent"] = 0.0
        df = recompute_derived(pd.DataFrame([row]))[C.FEATURES]
        out = df.iloc[0].to_dict()
        return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in out.items()}

    # ------------------------------------------------------------- components
    def stability(self, cf: dict, threshold: float) -> dict:
        """Share of bootstrap retrains under which the plan still clears the threshold."""
        boots = self.c.get("bootstrap_models") or []
        if not boots:
            return {"n_models": 0, "n_valid": None, "share": None, "badge": None}
        X = pd.DataFrame([cf])[C.FEATURES]
        risks = np.array([m.predict_proba(X)[:, 1][0] for m in boots])
        n_valid = int((risks < threshold).sum())
        share = n_valid / len(boots)
        return {"n_models": len(boots), "n_valid": n_valid, "share": share,
                "badge": stability_badge(share), "risk_range": [float(risks.min()), float(risks.max())]}

    def rule_comparison(self, x: dict, threshold: float, engine: RecourseEngine) -> dict:
        """Would the old rule-based advice clear the threshold (model-estimated)?"""
        thr = self.c["rule_thresholds"]
        fired = rules.describe(x, thr)
        plans = {"rule_minimum": rules.rule_minimum(x, thr), "rule_full": rules.rule_full(x, thr)}
        risks = self.predict_proba(pd.DataFrame(list(plans.values()))[C.FEATURES])
        out: dict = {"fired_rules": fired}
        for (name, cf), risk in zip(plans.items(), risks):
            d = deltas_from_counterfactual(x, cf)
            out[name] = {
                "new_risk": float(risk),
                "clears_threshold": bool(risk < threshold),
                "effort": float(engine.effort(d)[0]),
                "n_changed": int((np.abs(d) > 1e-9).sum()),
            }
        return out

    def assess(self, record: dict, cost_ratio: float | None = None, margin: float = 0.0,
               with_recourse: bool = True, with_explanation: bool = True) -> dict:
        """Full assessment of one project: risk, tier, conformal label, SHAP, advice."""
        x = self.prepare(record)
        X = pd.DataFrame([x])[C.FEATURES]
        p = float(self.predict_proba(X)[0])
        thr = self.threshold(cost_ratio)
        t = thr["threshold"]
        result: dict = {
            "input": x,
            "probability": p,
            "risk_tier": self.tiers.tier(p, t),
            "flagged": bool(p >= t),
            "threshold": t,
            "cost_ratio": thr["cost_ratio"],
            "conformal": {"label": self.conformal.labels(np.array([p]))[0],
                          "alpha": self.conformal.alpha, "qhat": self.conformal.qhat,
                          "target_coverage": 1 - self.conformal.alpha},
            "warnings": self.range_warnings(x),
            "model_version": None,
            "disclaimer": DISCLAIMER,
        }
        if with_explanation:
            result["top_factors"] = self.explainer.top_factors(X)
        if with_recourse:
            eng = self.engine(margin=margin)
            rec = eng.find(x, t)
            result["recourse"] = rec.to_dict()
            result["recourse"]["margin"] = margin
            result["rule_advice"] = self.rule_comparison(x, t, eng)
            result["stability"] = (self.stability(rec.counterfactual, t) if rec.status != "not_flagged"
                                   else {"n_models": 0, "n_valid": None, "share": None, "badge": None})
        return result

    def range_warnings(self, x: dict) -> list[str]:
        """Inputs outside the training range (model is extrapolating)."""
        out = []
        for f, r in self.c["feature_ranges"].items():
            v = float(x[f])
            if v < r["min"] or v > r["max"]:
                out.append(f"{C.LABELS[f]} = {v:g} is outside the training range "
                           f"[{r['min']:g}, {r['max']:g}]; the estimate is an extrapolation.")
        return out

    def quick(self, record: dict, cost_ratio: float | None = None) -> dict:
        """Fast what-if: probability, tier, conformal label only."""
        x = self.prepare(record)
        p = float(self.predict_proba(pd.DataFrame([x]))[0])
        t = self.threshold(cost_ratio)["threshold"]
        return {"input": x, "probability": p, "risk_tier": self.tiers.tier(p, t), "flagged": bool(p >= t),
                "threshold": t, "conformal_label": self.conformal.labels(np.array([p]))[0]}

    def score_frame(self, df: pd.DataFrame, cost_ratio: float | None = None) -> pd.DataFrame:
        """Vectorised scoring of many projects (no SHAP/recourse)."""
        p = self.predict_proba(df)
        t = self.threshold(cost_ratio)["threshold"]
        out = df.copy()
        out["delay_probability"] = np.round(p, 6)
        out["risk_tier"] = [self.tiers.tier(v, t) for v in p]
        out["flagged"] = p >= t
        out["conformal_label"] = self.conformal.labels(p)
        out["threshold"] = t
        return out


@lru_cache(maxsize=4)
def load_cached(path: str, mtime: float) -> ModelBundle:
    """Process-level cache keyed by path and modification time."""
    log.info("Loading model bundle %s", path)
    return ModelBundle.load(Path(path))
