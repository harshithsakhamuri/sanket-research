"""DiCE (random method) baseline with feasible per-project ranges."""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin

from bhoomiguard import config as C
from bhoomiguard.data import recompute_derived
from bhoomiguard.recourse import ACTION_FEATURES

log = logging.getLogger(__name__)


def available() -> tuple[bool, str]:
    try:
        import dice_ml  # noqa: F401
        from importlib.metadata import version
        return True, version("dice-ml")
    except Exception as exc:  # pragma: no cover
        return False, f"{type(exc).__name__}: {exc}"


class DiceModel(ClassifierMixin, BaseEstimator):
    """Production model behind DiCE; derived fields are recomputed before predicting."""

    def __init__(self, model=None, threshold: float = 0.5):
        self.model = model
        self.threshold = threshold
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):  # pragma: no cover - never refitted
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xd = recompute_derived(X.copy())
        for c in C.INTEGER_COLUMNS:
            Xd[c] = np.round(Xd[c].astype(float)).astype(np.int64)
        p = self.model.predict_proba(Xd[C.FEATURES])[:, 1]
        return np.c_[1 - p, p]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def _ranges(x: dict) -> dict[str, list]:
    r = {
        "acquired_land_parcels": [int(x["acquired_land_parcels"]), int(x["total_land_parcels"])],
        "compensation_pending": [0, int(x["compensation_pending"])],
        "legal_cases": [0, int(x["legal_cases"])],
        "documents_pending": [0, int(x["documents_pending"])],
        "objections_count": [0, int(x["objections_count"])],
        "survey_completed_percent": [float(x["survey_completed_percent"]), C.SURVEY_MAX],
        "approval_pending_days": [0, int(x["approval_pending_days"])],
    }
    return {k: v for k, v in r.items() if v[0] < v[1]}


def make_explainer(model, train_xy: pd.DataFrame, threshold: float):
    """DiCE explainer over the training split (one-off setup cost)."""
    os.environ["TQDM_DISABLE"] = "1"
    import dice_ml
    logging.getLogger("dice_ml").setLevel(logging.ERROR)
    data = dice_ml.Data(dataframe=train_xy, continuous_features=list(C.NUMERIC), outcome_name="y")
    dm = dice_ml.Model(model=DiceModel(model, threshold), backend="sklearn")
    return dice_ml.Dice(data, dm, method="random")


def counterfactual(exp, x: dict, threshold: float, seed: int, pid: str = "") -> dict | None:
    """One DiCE counterfactual with feasible ranges; None when DiCE finds none."""
    rng = _ranges(x)
    q = pd.DataFrame([x])[C.FEATURES]
    try:
        res = exp.generate_counterfactuals(
            q, total_CFs=1, desired_class=0, features_to_vary=list(rng), permitted_range=rng,
            random_seed=seed, stopping_threshold=min(0.999, 1 - threshold + 1e-6), verbose=False)
        cf = res.cf_examples_list[0].final_cfs_df
        if cf is None or len(cf) == 0:
            return None
        row = cf.drop(columns=["y"]).iloc[0].to_dict()
        for f in C.CATEGORICAL:
            row[f] = str(row[f])
        df = recompute_derived(pd.DataFrame([row])[C.FEATURES])
        for c in C.INTEGER_COLUMNS:
            df[c] = np.round(df[c].astype(float)).astype(np.int64)
        return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in df.iloc[0].to_dict().items()}
    except Exception as exc:  # DiCE raises when no CF is found
        log.debug("DiCE failed for %s: %s", pid, exc)
        return None


def _chunk(model, train_xy: pd.DataFrame, items: list[tuple[str, dict]], threshold: float, seed: int) -> list[dict | None]:
    exp = make_explainer(model, train_xy, threshold)
    return [counterfactual(exp, x, threshold, seed, pid) for pid, x in items]


def run(model, train_x: pd.DataFrame, train_y: np.ndarray, X: pd.DataFrame, ids: list[str],
        threshold: float, seed: int = C.SEED, n_jobs: int = -1, chunk: int = 40) -> list[dict | None]:
    """One DiCE counterfactual per project (None when DiCE finds none)."""
    train_xy = train_x[C.FEATURES].copy()
    train_xy["y"] = train_y
    items = [(pid, row) for pid, row in zip(ids, X[C.FEATURES].to_dict(orient="records"))]
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    parts = Parallel(n_jobs=n_jobs)(delayed(_chunk)(model, train_xy, ch, threshold, seed) for ch in chunks)
    return [r for p in parts for r in p]
