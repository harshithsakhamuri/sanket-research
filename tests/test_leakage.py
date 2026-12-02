"""Preprocessing and tuning never see held-out data."""
import numpy as np

from bhoomiguard import config as C
from bhoomiguard.benchmark import cv_folds
from bhoomiguard.data import features, target
from bhoomiguard.explain import base_pipeline
from bhoomiguard.models import make_pipeline


def test_scaler_fitted_on_training_fold_only(df):
    X, y = features(df), target(df)
    tr, te = cv_folds(y)[0]
    pipe = make_pipeline("lr").fit(X.iloc[tr], y[tr])
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    fold_mean = X.iloc[tr][C.NUMERIC].mean().to_numpy()
    full_mean = X[C.NUMERIC].mean().to_numpy()
    assert np.allclose(scaler.mean_, fold_mean)
    assert not np.allclose(scaler.mean_, full_mean)


def test_transformed_columns_exclude_id_and_target(df):
    X, y = features(df), target(df)
    pipe = make_pipeline("lr").fit(X, y)
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    assert not any(C.TARGET in n or C.ID_COL in n for n in names)


def test_cv_folds_disjoint_and_cover_all(df):
    y = target(df)
    folds = cv_folds(y)
    assert len(folds) == C.CV_FOLDS * C.CV_REPEATS
    for tr, te in folds:
        assert not set(tr) & set(te)
        assert len(tr) + len(te) == len(y)


def test_calibrated_model_preprocessing_sees_only_train(parts, lr_model):
    pipe = base_pipeline(lr_model)
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    assert np.allclose(scaler.mean_, parts["train"][C.NUMERIC].mean().to_numpy())


def test_threshold_tuned_on_validation_only(parts, lr_model, lr_threshold):
    from bhoomiguard.decision import cost_threshold
    pv = lr_model.predict_proba(features(parts["val"]))[:, 1]
    pt = lr_model.predict_proba(features(parts["test"]))[:, 1]
    assert cost_threshold(target(parts["val"]), pv, C.DEFAULT_COST_RATIO)["threshold"] == lr_threshold
    # a threshold tuned on test would generally differ: tuning is not done there
    assert 0 < lr_threshold < 1 and not np.isnan(pt).any()
