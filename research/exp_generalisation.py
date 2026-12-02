"""E9-E10 - leave-one-district-out validation, learning curves and feature ablations."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, learning_curve

from bhoomiguard import config as C
from bhoomiguard.benchmark import pairwise_tests, run_cv, summarise
from bhoomiguard.data import features, target
from bhoomiguard.metrics import threshold_free
from bhoomiguard.models import make_pipeline
from bhoomiguard.training import fit_calibrated

from .common import Context, save_csv, save_json

log = logging.getLogger(__name__)
TRAIN_SIZES = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]

ABLATIONS: dict[str, list[str]] = {
    "full": C.FEATURES,
    "drop_district": [f for f in C.FEATURES if f != "district"],
    "drop_stage": [f for f in C.FEATURES if f != "current_stage"],
    "drop_derived": [f for f in C.FEATURES if f not in C.DERIVED],
    "drop_previous_delay": [f for f in C.FEATURES if f != "previous_delay_days"],
    "actionable_only": list(C.ACTIONABLE),
}


def _lodo_fold(name: str, method: str, df: pd.DataFrame, district: str) -> dict:
    tr = df[df.district != district]
    te = df[df.district == district]
    model = fit_calibrated(name, method, features(tr), target(tr), C.SEED, n_jobs=1)
    p = model.predict_proba(features(te))[:, 1]
    return {"district": district, "n_test": int(len(te)), "delay_rate": float(target(te).mean()),
            **threshold_free(target(te), p)}


def run(ctx: Context) -> None:
    name = ctx.bundle.c["model_name"]
    method = ctx.bundle.c["calibration"]["chosen"]
    # ---- leave-one-district-out
    districts = sorted(ctx.df.district.unique())
    rows = Parallel(n_jobs=-1)(delayed(_lodo_fold)(name, method, ctx.df, d) for d in districts)
    lodo = pd.DataFrame(rows)
    save_csv("lodo.csv", lodo)
    cv = next(r for r in ctx.benchmark["summary"] if r["model"] == name)
    save_json("lodo.json", {
        "model": name, "n_districts": len(districts),
        "auc_mean": float(lodo.auc.mean()), "auc_std": float(lodo.auc.std()),
        "auc_min": float(lodo.auc.min()), "auc_max": float(lodo.auc.max()),
        "brier_mean": float(lodo.brier.mean()), "ece_mean": float(lodo.ece.mean()),
        "random_cv_auc_mean": cv["auc_mean"], "random_cv_auc_std": cv["auc_std"],
        "auc_gap_random_minus_lodo": cv["auc_mean"] - float(lodo.auc.mean()),
    })
    # ---- learning curve on the development split (train + validation)
    dev = pd.concat([ctx.train, ctx.val], ignore_index=True)
    X, y = features(dev), target(dev)
    lc_rows = []
    for key in sorted({name, "lr"}):
        for scoring in ("roc_auc", "neg_brier_score"):
            sizes, tr_s, va_s = learning_curve(
                make_pipeline(key, C.SEED), X, y, train_sizes=TRAIN_SIZES,
                cv=StratifiedKFold(5, shuffle=True, random_state=C.SEED), scoring=scoring,
                n_jobs=-1, shuffle=True, random_state=C.SEED)
            sign = -1 if scoring.startswith("neg_") else 1
            for s, a, b in zip(sizes, tr_s, va_s):
                lc_rows.append({"model": key, "metric": scoring.replace("neg_", ""), "train_size": int(s),
                                "train_mean": sign * a.mean(), "train_std": a.std(),
                                "val_mean": sign * b.mean(), "val_std": b.std()})
    save_csv("learning_curve.csv", pd.DataFrame(lc_rows))
    # ---- feature ablations on the shared 5x3 folds
    parts = []
    for abl, feats in ABLATIONS.items():
        pf = run_cv(ctx.df, [name], feature_list=feats)
        pf["model"] = abl
        parts.append(pf)
    per_fold = pd.concat(parts, ignore_index=True)
    save_csv("ablation_folds.csv", per_fold)
    summ = summarise(per_fold).rename(columns={"model": "ablation"})
    summ["n_features"] = summ["ablation"].map(lambda a: len(ABLATIONS[a]))
    tests = pd.DataFrame(pairwise_tests(per_fold, "full", ["auc", "brier"]))
    save_csv("ablations.csv", summ)
    save_csv("ablation_tests.csv", tests)
    save_json("ablations.json", {"model": name, "summary": summ.to_dict(orient="records"),
                                 "nadeau_bengio_full_vs": tests.to_dict(orient="records"),
                                 "features": ABLATIONS})
