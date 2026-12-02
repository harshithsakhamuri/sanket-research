"""E8 - stability under 10 bootstrap retrains: SHAP top-1 agreement and advice validity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhoomiguard.explain import ShapExplainer

from .common import Context, RESULTS, save_csv, save_json
from .exp_advice import actionable_shap


def run(ctx: Context) -> None:
    b = ctx.bundle
    Xte = ctx.Xte
    p = b.predict_proba(Xte)
    flagged = p >= ctx.threshold
    g0, _ = b.explainer.explain(Xte)
    top0 = g0.abs().idxmax(axis=1).to_numpy()
    a0 = actionable_shap(g0)
    lever0 = a0.idxmax(axis=1).to_numpy()
    top3_0 = [set(r.abs().nlargest(3).index) for _, r in g0.iterrows()]
    ours = pd.read_csv(RESULTS / "advice_ours.csv")
    rows = []
    per = pd.DataFrame({"project_id": ctx.test["project_id"].astype(str), "flagged": flagged})
    for i, m in enumerate(b.c["bootstrap_models"]):
        ex = ShapExplainer(m, b.c["shap_background"])
        g, _ = ex.explain(Xte)
        top = g.abs().idxmax(axis=1).to_numpy()
        lever = actionable_shap(g).idxmax(axis=1).to_numpy()
        top3 = [set(r.abs().nlargest(3).index) for _, r in g.iterrows()]
        found = ours[ours.status == "found"]
        per[f"top1_agree_{i}"] = top == top0
        per[f"lever_agree_{i}"] = lever == lever0
        rows.append({
            "bootstrap": i,
            "top1_agreement_all": float((top == top0).mean()),
            "top1_agreement_flagged": float((top[flagged] == top0[flagged]).mean()),
            "top_actionable_lever_agreement_flagged": float((lever[flagged] == lever0[flagged]).mean()),
            "top3_jaccard_all": float(np.mean([len(a & c) / len(a | c) for a, c in zip(top3, top3_0)])),
            "advice_valid_share": float(ours[f"valid_boot_{i}"].mean()),
            "advice_valid_share_found_only": float(found[f"valid_boot_{i}"].mean()) if len(found) else None,
            "flag_agreement": float(((m.predict_proba(Xte)[:, 1] >= ctx.threshold) == flagged).mean()),
        })
    df = pd.DataFrame(rows)
    save_csv("stability.csv", df)
    save_csv("stability_per_project.csv", per)
    per_project = ours[[c for c in ours.columns if c.startswith("valid_boot_")]].mean(axis=1)
    found_mask = ours.status == "found"
    save_json("stability.json", {
        "n_bootstrap": len(rows), "n_test": int(len(Xte)), "n_flagged": int(flagged.sum()),
        "mean": df.drop(columns="bootstrap").mean().to_dict(),
        "std": df.drop(columns="bootstrap").std().to_dict(),
        "advice_badge_distribution_found": {
            "stable_ge_0.9": float((per_project[found_mask] >= 0.9).mean()),
            "moderate_0.6_0.9": float(((per_project[found_mask] >= 0.6) & (per_project[found_mask] < 0.9)).mean()),
            "fragile_lt_0.6": float((per_project[found_mask] < 0.6).mean()),
        },
        "top1_feature_distribution_production": pd.Series(top0).value_counts(normalize=True).to_dict(),
    })
