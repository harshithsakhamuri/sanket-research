"""E5 - monotone-constrained vs unconstrained LightGBM (identical hyper-parameters).

Compared on: 5x3 CV accuracy/calibration (Nadeau-Bengio tests), the rate of
monotonicity violations along feasible action directions on test projects,
and recourse validity (success rate, effort, validity under each model's own
10 bootstrap retrains).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from bhoomiguard import config as C
from bhoomiguard.benchmark import pairwise_tests, run_cv, summarise
from bhoomiguard.data import features, mad, target
from bhoomiguard.decision import cost_threshold
from bhoomiguard.metrics import threshold_free
from bhoomiguard.recourse import ACTION_FEATURES
from bhoomiguard.training import bootstrap_models, fit_calibrated

from . import recourse_runner
from .common import Context, save_csv, save_json

log = logging.getLogger(__name__)
PAIR = ["lgbm", "lgbm_mono"]
FRACTIONS = [0.1, 0.25, 0.5, 1.0]


def feasible_move(X: pd.DataFrame, feature: str, frac: float) -> tuple[pd.DataFrame, np.ndarray]:
    """Move one actionable feature by ``frac`` of its feasible range for every row
    (derived fields recomputed). Returns the moved frame and a mask of rows that changed."""
    from bhoomiguard.data import recompute_derived
    Xn = X[C.FEATURES].copy()
    if feature == "acquired_land_parcels":
        rng = (X["total_land_parcels"] - X["acquired_land_parcels"]).to_numpy(float)
    elif feature == "survey_completed_percent":
        rng = (C.SURVEY_MAX - X[feature]).to_numpy(float)
    else:
        rng = X[feature].to_numpy(float)
    delta = np.round(frac * rng, 1) if feature == "survey_completed_percent" else np.round(frac * rng)
    new = X[feature].to_numpy(float) + C.ACTIONABLE[feature] * delta
    Xn[feature] = np.round(new, 1) if feature == "survey_completed_percent" else new.astype(np.int64)
    return recompute_derived(Xn)[C.FEATURES], delta > 0


def violation_rates(model, X: pd.DataFrame) -> dict:
    """Share of (project, feature, step) moves in the feasible direction that RAISE risk."""
    base = model.predict_proba(X[C.FEATURES])[:, 1]
    per_feature = {}
    total_v = total_n = 0
    proj_v = np.zeros(len(X), dtype=int)
    proj_n = np.zeros(len(X), dtype=int)
    for f in ACTION_FEATURES:
        v = n = 0
        for frac in FRACTIONS:
            Xn, moved = feasible_move(X, f, frac)
            new = model.predict_proba(Xn)[:, 1]
            v += int(((new > base + 1e-9) & moved).sum())
            n += int(moved.sum())
            proj_v += ((new > base + 1e-9) & moved).astype(int)
            proj_n += moved.astype(int)
        per_feature[f] = {"violations": v, "moves": n, "rate": v / n if n else None}
        total_v += v
        total_n += n
    return {"overall_rate": total_v / total_n, "violations": total_v, "moves": total_n,
            "per_feature": per_feature, "fractions": FRACTIONS,
            "_per_project": {"violations": proj_v, "moves": proj_n}}


def run(ctx: Context) -> None:
    per_fold = run_cv(ctx.df, PAIR)
    save_csv("monotone_cv_folds.csv", per_fold)
    summ = summarise(per_fold)
    tests = pairwise_tests(per_fold, "lgbm_mono", ["auc", "pr_auc", "brier", "ece", "f1", "f2"])
    Xtr, ytr = features(ctx.train), target(ctx.train)
    Xva, yva = features(ctx.val), target(ctx.val)
    Xte, yte = ctx.Xte, ctx.yte
    method = ctx.bundle.c["calibration"]["chosen"]
    ratio = ctx.bundle.c["default_cost_ratio"]
    mads = {f: mad(ctx.train[f]) for f in C.NUMERIC}
    out = {"calibration_method": method, "cost_ratio": ratio, "cv_summary": summ.to_dict(orient="records"),
           "nadeau_bengio_mono_vs_unconstrained": tests, "models": {}}
    per_rows = []
    for name in PAIR:
        model = fit_calibrated(name, method, Xtr, ytr, C.SEED)
        t = cost_threshold(yva, model.predict_proba(Xva)[:, 1], ratio)["threshold"]
        p_te = model.predict_proba(Xte)[:, 1]
        viol = violation_rates(model, Xte)
        pp = viol.pop("_per_project")
        per_rows.append(pd.DataFrame({"model": name, "project_id": ctx.test["project_id"].astype(str), "y": yte,
                                      "p": p_te, "violations": pp["violations"], "moves": pp["moves"]}))
        log.info("%s: monotonicity violation rate %.4f", name, viol["overall_rate"])
        fl = np.flatnonzero(p_te >= t)
        Xf = Xte.iloc[fl].reset_index(drop=True)
        ids = ctx.test["project_id"].iloc[fl].astype(str).tolist()
        rec = recourse_runner.run(model, mads, Xf, ids, t)
        boots = bootstrap_models(name, method, Xtr, ytr, C.SEED)
        res = [r["margin_0.0"] for r in rec]
        CF = pd.DataFrame([r["cf"] for r in res])[C.FEATURES]
        bv = np.column_stack([m.predict_proba(CF)[:, 1] < t for m in boots]).mean(axis=1)
        found = np.array([r["status"] == "found" for r in res])
        out["models"][name] = {
            "threshold": t, "test": threshold_free(yte, p_te), "monotonicity": viol,
            "n_flagged": int(len(fl)), "recourse_found_rate": float(found.mean()),
            "median_effort_found": float(np.median([r["effort"] for r, f in zip(res, found) if f])) if found.any() else None,
            "mean_features_changed_found": float(np.mean([r["n_changed"] for r, f in zip(res, found) if f])) if found.any() else None,
            "bootstrap_validity_found": float(bv[found].mean()) if found.any() else None,
            "share_stable_found": float((bv[found] >= 0.9).mean()) if found.any() else None,
        }
    prod = violation_rates(ctx.bundle.model, Xte)
    pp = prod.pop("_per_project")
    per_rows.append(pd.DataFrame({"model": "production", "project_id": ctx.test["project_id"].astype(str), "y": yte,
                                  "p": ctx.bundle.predict_proba(Xte), "violations": pp["violations"],
                                  "moves": pp["moves"]}))
    save_csv("monotone_per_project.csv", pd.concat(per_rows, ignore_index=True))
    out["production_model_monotonicity"] = {"model": ctx.bundle.c["model_name"], **prod}
    save_json("monotone.json", out)
