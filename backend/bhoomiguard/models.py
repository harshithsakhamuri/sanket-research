"""Model zoo. Every model is a full Pipeline (preprocessing + classifier) so
preprocessing is always re-fitted inside each training fold."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from . import config as C

#: Display names used in tables and figures.
MODEL_LABELS: dict[str, str] = {
    "majority": "Majority baseline",
    "stage_lr": "Stage-only LR",
    "lr": "Logistic regression",
    "dt": "Decision tree",
    "rf": "Random forest",
    "gb": "Gradient boosting",
    "svc": "SVC (RBF)",
    "hgb": "HistGB",
    "lgbm": "LightGBM",
    "xgb": "XGBoost",
    "lgbm_mono": "LightGBM (monotone)",
}
BENCHMARK_MODELS: list[str] = [
    "majority", "stage_lr", "lr", "dt", "rf", "gb", "svc", "hgb", "lgbm", "xgb",
]

LGBM_PARAMS: dict[str, Any] = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
)


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Scale numerics and one-hot encode categoricals (fitted per fold)."""
    transformers = []
    if numeric:
        transformers.append(("num", StandardScaler(), list(numeric)))
    if categorical:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(categorical))
        )
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    return ct.set_output(transform="pandas")


def original_feature(transformed_name: str, categorical: list[str] | None = None) -> str:
    """Map a transformed column name (``num__x`` / ``cat__district_Surat``) back to its source."""
    prefix, _, rest = transformed_name.partition("__")
    if prefix == "num":
        return rest
    for cat in categorical or C.CATEGORICAL:
        if rest.startswith(cat + "_"):
            return cat
    raise KeyError(transformed_name)


class NamedMonotoneLGBM(ClassifierMixin, BaseEstimator):
    """LightGBM whose monotone constraints are matched to input columns by name.

    With ``constraints=None`` it is an ordinary LightGBM with identical
    hyper-parameters, which makes the constrained/unconstrained comparison exact.
    """

    def __init__(
        self,
        constraints: dict[str, int] | None = None,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        min_child_samples: int = 40,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = C.SEED,
        n_jobs: int = 1,
    ) -> None:
        self.constraints = constraints
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "NamedMonotoneLGBM":
        names = list(X.columns)
        params: dict[str, Any] = dict(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        if self.constraints:
            vec = []
            for n in names:
                try:
                    vec.append(int(self.constraints.get(original_feature(n), 0)))
                except KeyError:
                    vec.append(0)
            params["monotone_constraints"] = vec
            params["monotone_constraints_method"] = "intermediate"
        self.model_ = LGBMClassifier(**params)
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        self.feature_names_in_ = np.array(names, dtype=object)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)


def make_classifier(name: str, seed: int = C.SEED, n_jobs: int = 1) -> BaseEstimator:
    """Instantiate the (unfitted) classifier for a model key."""
    if name == "majority":
        return DummyClassifier(strategy="prior")
    if name in ("stage_lr", "lr"):
        return LogisticRegression(max_iter=5000, C=1.0)
    if name == "dt":
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=n_jobs
        )
    if name == "gb":
        return GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed
        )
    if name == "svc":
        # Platt-scaled SVC (the sklearn>=1.9 replacement for SVC(probability=True)).
        return CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed),
            method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=seed), ensemble=False,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
            random_state=seed,
        )
    if name == "lgbm":
        return NamedMonotoneLGBM(constraints=None, random_state=seed, n_jobs=n_jobs)
    if name == "lgbm_mono":
        return NamedMonotoneLGBM(constraints=dict(C.MONOTONE), random_state=seed, n_jobs=n_jobs)
    if name == "xgb":
        return XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=n_jobs,
            tree_method="hist",
        )
    raise KeyError(f"Unknown model '{name}'")


def model_features(name: str, features: list[str] | None = None) -> tuple[list[str], list[str]]:
    """(numeric, categorical) inputs used by a model key."""
    if name == "stage_lr":
        return [], ["current_stage"]
    feats = features or C.FEATURES
    return [f for f in feats if f in C.NUMERIC], [f for f in feats if f in C.CATEGORICAL]


def make_pipeline(
    name: str, seed: int = C.SEED, features: list[str] | None = None, n_jobs: int = 1
) -> Pipeline:
    """Full unfitted pipeline (preprocessor + classifier) for a model key."""
    numeric, categorical = model_features(name, features)
    return Pipeline(
        [("prep", make_preprocessor(numeric, categorical)), ("clf", make_classifier(name, seed, n_jobs))]
    )


def describe_model(name: str) -> dict[str, Any]:
    """Hyper-parameters of a model key, for metadata and the model card."""
    clf = make_classifier(name)
    params = {k: v for k, v in clf.get_params().items() if not callable(v)}
    return {"key": name, "label": MODEL_LABELS.get(name, name), "class": type(clf).__name__,
            "params": {k: (v if isinstance(v, (int, float, str, bool, type(None), dict)) else str(v))
                       for k, v in params.items()}}
