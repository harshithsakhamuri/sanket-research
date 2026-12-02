"""E2-E4 - production model, calibration, conformal prediction and the decision layer."""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhoomiguard.calibration import make_calibrated
from bhoomiguard.conformal import SplitConformal
from bhoomiguard.data import features, target
from bhoomiguard.decision import COST_RATIO_GRID, cost_threshold, decision_curve, expected_cost
from bhoomiguard.metrics import at_threshold, reliability_table, threshold_free
from bhoomiguard.models import make_pipeline
from bhoomiguard.stats import wilson_ci
from bhoomiguard import config as C

from .common import Context, save_csv, save_json

ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def run(ctx: Context) -> None:
    b = ctx.bundle
    c = b.c
    Xtr, ytr = features(ctx.train), target(ctx.train)
    Xte, yte = ctx.Xte, ctx.yte
    p_va, y_va = c["val_p"], c["val_y"]
    p_te = b.predict_proba(Xte)
    t = ctx.threshold

    test = {k: v for k, v in c["metrics"]["test"].items()
            if k not in ("reliability", "reliability_uncalibrated")}
    save_json("production_model.json", {
        "metadata": b.metadata, "cv_summary_selected": c["metrics"]["cv"],
        "default_threshold": c["default_threshold"], "tiers": c["tiers"],
        "conformal": c["conformal"], "test": test, "validation": c["metrics"]["validation"],
    })

    # ---- calibration: CV selection + held-out comparison of all variants
    name = c["model_name"]
    variants = {
        "uncalibrated": make_pipeline(name, C.SEED).fit(Xtr, ytr),
        c["calibration"]["chosen"]: b.model,
    }
    other = "isotonic" if c["calibration"]["chosen"] == "sigmoid" else "sigmoid"
    m_other = make_calibrated(name, other, C.SEED)
    m_other.set_params(n_jobs=5)
    variants[other] = m_other.fit(Xtr, ytr)
    rel_rows, test_cal = [], {}
    preds = {}
    for vname, model in variants.items():
        p = model.predict_proba(Xte)[:, 1]
        preds[f"p_{vname}"] = p
        test_cal[vname] = threshold_free(yte, p)
        for r in reliability_table(yte, p):
            rel_rows.append({"variant": vname, **r})
    save_csv("reliability.csv", pd.DataFrame(rel_rows))
    save_csv("test_predictions.csv", pd.DataFrame({
        "project_id": ctx.test["project_id"].astype(str), "stage": ctx.test["current_stage"].astype(str),
        "y": yte, "p_production": p_te, **preds}))
    save_json("calibration.json", {
        "chosen": c["calibration"]["chosen"], "rule": c["calibration"]["rule"],
        "cv_metrics_training": c["calibration"]["cv_metrics"], "test_metrics": test_cal,
    })

    # ---- conformal prediction
    rows = []
    for a in ALPHAS:
        cp = SplitConformal.fit(p_va, y_va, a)
        rows.append(cp.evaluate(p_te, yte))
    save_csv("conformal_alpha.csv", pd.DataFrame(rows))
    cp = b.conformal
    labels = np.array(cp.labels(p_te))
    has0, has1 = cp.sets(p_te)
    covered = np.where(yte == 1, has1, has0)
    by_stage = []
    for stage, idx in ctx.test.groupby("current_stage").groups.items():
        idx = np.asarray(idx)
        by_stage.append({"stage": stage, "n": int(len(idx)), "coverage": float(covered[idx].mean()),
                         "share_uncertain": float((labels[idx] == "uncertain").mean())})
    label_acc = {}
    for lab, yv in (("delay", 1), ("no delay", 0)):
        m = labels == lab
        label_acc[lab] = {"n": int(m.sum()), "share": float(m.mean()),
                          "observed_delay_rate": float(yte[m].mean()) if m.any() else None}
    label_acc["uncertain"] = {"n": int((labels == "uncertain").sum()), "share": float((labels == "uncertain").mean()),
                              "observed_delay_rate": float(yte[labels == "uncertain"].mean())
                              if (labels == "uncertain").any() else None}
    save_json("conformal.json", {"main": cp.evaluate(p_te, yte), "n_calibration": cp.n_calibration,
                                 "calibration_split": "validation", "by_stage": by_stage, "by_label": label_acc})

    # ---- cost-sensitive decision layer
    rows = []
    for r in COST_RATIO_GRID:
        tuned = cost_threshold(y_va, p_va, r)
        m = at_threshold(yte, p_te, tuned["threshold"])
        rows.append({
            "cost_ratio": r, "threshold_tuned": tuned["threshold"], "threshold_bayes": tuned["bayes_threshold"],
            "test_cost_tuned": expected_cost(yte, p_te, tuned["threshold"], r),
            "test_cost_bayes": expected_cost(yte, p_te, tuned["bayes_threshold"], r),
            "test_cost_fixed_0_5": expected_cost(yte, p_te, 0.5, r),
            "test_cost_flag_all": expected_cost(yte, p_te, 0.0, r),
            "test_cost_flag_none": expected_cost(yte, p_te, 1.01, r),
            "recall": m["recall"], "precision": m["precision"], "flag_rate": m["flag_rate"],
            "f1": m["f1"], "f2": m["f2"],
        })
    save_csv("threshold_by_cost_ratio.csv", pd.DataFrame(rows))
    dc = pd.DataFrame(decision_curve(yte, p_te))
    save_csv("decision_curve.csv", dc)
    tiers = np.array([b.tiers.tier(p, t) for p in p_te])
    tier_rows = []
    for name_t in ["Low", "Medium", "High", "Critical"]:
        m = tiers == name_t
        k, n = int(yte[m].sum()), int(m.sum())
        lo, hi = wilson_ci(k, n) if n else (None, None)
        tier_rows.append({"tier": name_t, "n": n, "delayed": k, "observed_delay_rate": k / n if n else None,
                          "ci_low": lo, "ci_high": hi,
                          "mean_predicted": float(p_te[m].mean()) if n else None})
    save_csv("tier_rates.csv", pd.DataFrame(tier_rows))
    useful = dc[dc.net_benefit_model > np.maximum(dc.net_benefit_all, 0) + 1e-12]
    save_json("decision.json", {
        "default_cost_ratio": c["default_cost_ratio"], "default_threshold": c["default_threshold"],
        "test_at_default": at_threshold(yte, p_te, t), "tiers": c["tiers"], "tier_rates_test": tier_rows,
        "net_benefit_at_default": float(dc.iloc[(dc.threshold - t).abs().argmin()].net_benefit_model),
        "model_beats_defaults_threshold_range": [float(useful.threshold.min()), float(useful.threshold.max())]
        if len(useful) else None,
    })
