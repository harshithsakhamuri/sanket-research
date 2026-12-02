"""E11 - portfolio bottleneck analysis (descriptive, held-out test split).

* SHAP and permutation importance grouped by stage (with sample sizes);
* share of flagged projects whose minimal action set needs each actionable
  factor, and whose top positive SHAP lever is that factor.
Stages with fewer than ``MIN_N`` test projects are reported but not interpreted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from bhoomiguard import config as C
from bhoomiguard.recourse import ACTION_FEATURES

from .common import Context, RESULTS, save_csv, save_json

MIN_N = 100


def run(ctx: Context) -> None:
    b = ctx.bundle
    Xte, yte = ctx.Xte, ctx.yte
    grouped, base = b.explainer.explain(Xte)
    stage = Xte["current_stage"].astype(str).to_numpy()
    rows = []
    for s in sorted(set(stage)):
        m = stage == s
        for f in C.FEATURES:
            rows.append({"stage": s, "n": int(m.sum()), "feature": f,
                         "mean_abs_shap": float(grouped.loc[m, f].abs().mean()),
                         "mean_shap": float(grouped.loc[m, f].mean()), "reliable": bool(m.sum() >= MIN_N)})
    for f in C.FEATURES:
        rows.append({"stage": "ALL", "n": int(len(Xte)), "feature": f,
                     "mean_abs_shap": float(grouped[f].abs().mean()), "mean_shap": float(grouped[f].mean()),
                     "reliable": True})
    shap_df = pd.DataFrame(rows)
    save_csv("bottleneck_shap_by_stage.csv", shap_df)
    pd.DataFrame(grouped).assign(stage_label=stage).to_csv(RESULTS / "shap_values_test.csv", index=False)

    perm_rows = []
    groups = [("ALL", np.ones(len(Xte), dtype=bool))] + [(s, stage == s) for s in sorted(set(stage))]
    for s, m in groups:
        n = int(m.sum())
        if n < MIN_N or len(set(yte[m])) < 2:
            perm_rows.append({"stage": s, "n": n, "feature": None, "importance_mean": None,
                              "importance_std": None, "note": f"not computed (n={n} < {MIN_N} or one class)"})
            continue
        pi = permutation_importance(b.model, Xte[m], yte[m], scoring="roc_auc", n_repeats=10,
                                    random_state=C.SEED, n_jobs=-1)
        for f, mu, sd in zip(Xte.columns, pi.importances_mean, pi.importances_std):
            perm_rows.append({"stage": s, "n": n, "feature": f, "importance_mean": float(mu),
                              "importance_std": float(sd), "note": ""})
    save_csv("bottleneck_permutation_by_stage.csv", pd.DataFrame(perm_rows))

    ours = pd.read_csv(RESULTS / "advice_ours.csv")
    ours["features"] = ours["features"].fillna("")
    block_rows = []
    for s, g in [("ALL", ours)] + list(ours.groupby("stage")):
        n = len(g)
        for f in ACTION_FEATURES:
            block_rows.append({
                "stage": s, "n_flagged": n, "factor": f,
                "share_in_minimal_action_set": float(g["features"].str.split(";").apply(lambda xs: f in xs).mean()),
                "share_top_shap_lever": float((g["top_shap_lever"] == f).mean()),
                "reliable": bool(n >= MIN_N),
            })
    blk = pd.DataFrame(block_rows)
    save_csv("bottlenecks.csv", blk)
    all_rows = blk[blk.stage == "ALL"].sort_values("share_in_minimal_action_set", ascending=False)
    stage_n = ctx.df["current_stage"].value_counts().to_dict()
    save_json("bottlenecks.json", {
        "scope": "flagged projects in the held-out test split (descriptive, not real-time tracking)",
        "min_n_for_interpretation": MIN_N,
        "stage_sizes_full_dataset": stage_n,
        "stage_sizes_test": pd.Series(stage).value_counts().to_dict(),
        "flagged_by_stage_test": ours["stage"].value_counts().to_dict(),
        "overall_factor_shares": all_rows.to_dict(orient="records"),
        "shap_base_value_log_odds": base,
    })
