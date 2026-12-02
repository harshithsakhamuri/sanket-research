"""E6 - advice audit: constraint-aware recourse vs baselines on every flagged test project.

Metrics per (method, project): validity under the production model,
MAD-scaled L1 effort, actionable features changed, plausibility (1-NN distance
to training data vs the training leave-one-out q95), immutable and direction
violations, identity violations, and robustness (validity under 10 bootstrap
retrains + calibrated LR + calibrated RF). Paired Wilcoxon / McNemar tests
compare our method with every baseline. Also: sensitivity to cost weights and
to the safety margin.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from bhoomiguard import config as C
from bhoomiguard import rules
from bhoomiguard.data import features, target
from bhoomiguard.recourse import ACTION_FEATURES, DIRECTIONS
from bhoomiguard.stats import mcnemar_exact, wilcoxon_paired
from bhoomiguard.training import fit_calibrated

from . import dice_runner, recourse_runner
from .common import Context, save_csv, save_json

log = logging.getLogger(__name__)
METHODS = ["ours", "ours_margin_0.05", "rule_minimum", "rule_full", "shap_top1", "shap_top2",
           "shap_top3", "nun", "dice", "maximal"]
METHOD_LABELS = {
    "ours": "Ours (constraint-aware)", "ours_margin_0.05": "Ours + margin 0.05",
    "rule_minimum": "Rule-minimum", "rule_full": "Rule-full", "shap_top1": "SHAP top-1",
    "shap_top2": "SHAP top-2", "shap_top3": "SHAP top-3", "nun": "Nearest unlike neighbour",
    "dice": "DiCE (random)", "maximal": "Maximal action",
}
PARCEL_GROUP = ["acquired_land_parcels", "pending_land_parcels", "land_pending_percent"]


def _native(d: dict) -> dict:
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in d.items()}


def actionable_shap(grouped: pd.DataFrame) -> pd.DataFrame:
    """SHAP per actionable lever; parcel-derived columns are credited to acquired parcels."""
    out = pd.DataFrame({f: grouped[f] for f in ACTION_FEATURES})
    out["acquired_land_parcels"] = grouped[PARCEL_GROUP].sum(axis=1)
    return out


def shap_top_k(eng, records: list[dict], g: pd.DataFrame, k: int) -> list[dict]:
    """Fully resolve the k actionable levers with the largest positive SHAP contribution."""
    out = []
    for i, x in enumerate(records):
        rng = eng.feasible_range(x)
        s = g.iloc[i]
        levers = [f for f in s.sort_values(ascending=False).index
                  if s[f] > 0 and rng[ACTION_FEATURES.index(f)] > 0][:k]
        plan = {}
        for f in levers:
            j = ACTION_FEATURES.index(f)
            plan[f] = float(x[f]) + DIRECTIONS[j] * rng[j]
        out.append(_native(eng.apply_plan(x, plan).iloc[0].to_dict()))
    return out


def nearest_unlike(records: list[dict], cand: pd.DataFrame, mad: dict) -> list[dict]:
    """Nearest training project the model scores below threshold (MAD-L1 + category mismatch)."""
    scale = np.array([mad[f] for f in C.NUMERIC])
    cn = cand[C.NUMERIC].to_numpy(float) / scale
    cc = cand[C.CATEGORICAL].astype(str).to_numpy()
    out = []
    for x in records:
        xn = np.array([x[f] for f in C.NUMERIC], dtype=float) / scale
        d = np.abs(cn - xn).sum(axis=1) + (cc != np.array([str(x[f]) for f in C.CATEGORICAL])).sum(axis=1)
        out.append(_native(cand.iloc[int(np.argmin(d))][C.FEATURES].to_dict()))
    return out


class Plausibility:
    """1-NN MAD-L1 distance to training numerics; q95 of leave-one-out training distances."""

    def __init__(self, Xtr: pd.DataFrame, mad: dict):
        self.scale = np.array([mad[f] for f in C.NUMERIC])
        z = Xtr[C.NUMERIC].to_numpy(float) / self.scale
        self.nn = NearestNeighbors(n_neighbors=2, metric="manhattan").fit(z)
        d, _ = self.nn.kneighbors(z)
        self.q95 = float(np.quantile(d[:, 1], 0.95))

    def distance(self, X: pd.DataFrame) -> np.ndarray:
        d, _ = self.nn.kneighbors(X[C.NUMERIC].to_numpy(float) / self.scale, n_neighbors=1)
        return d[:, 0]


def evaluate(method: str, cfs: list[dict], records: list[dict], ids: list[str], stages: list[str],
             risk0: np.ndarray, b, t: float, alt: dict, plaus: Plausibility, found: np.ndarray | None = None
             ) -> pd.DataFrame:
    CF = pd.DataFrame(cfs)[C.FEATURES]
    X0 = pd.DataFrame(records)[C.FEATURES]
    for c in C.CATEGORICAL:
        CF[c] = CF[c].astype(str)
    new_risk = b.predict_proba(CF)
    mad = np.array([b.c["mad"][f] for f in ACTION_FEATURES])
    delta = (CF[ACTION_FEATURES].to_numpy(float) - X0[ACTION_FEATURES].to_numpy(float)) * DIRECTIONS
    changed = np.abs(delta) > 1e-9
    imm = np.zeros(len(CF), dtype=int)
    for f in C.IMMUTABLE:
        if f in C.CATEGORICAL:
            imm += (CF[f].astype(str).to_numpy() != X0[f].astype(str).to_numpy())
        else:
            imm += ~np.isclose(CF[f].to_numpy(float), X0[f].to_numpy(float))
    pend = CF["total_land_parcels"] - CF["acquired_land_parcels"]
    pct = np.round(pend / CF["total_land_parcels"] * 100, 2)
    ident = (pend.to_numpy() != CF["pending_land_parcels"].to_numpy()) | (np.abs(pct - CF["land_pending_percent"]).to_numpy() > 0.011)
    alt_valid = np.column_stack([m.predict_proba(CF)[:, 1] < t for m in alt.values()])
    boot_cols = [i for i, n in enumerate(alt) if n.startswith("boot_")]
    dist = plaus.distance(CF)
    df = pd.DataFrame({
        "method": method, "project_id": ids, "stage": stages, "risk": risk0, "new_risk": new_risk,
        "valid": new_risk < t, "effort": (np.abs(delta) / mad).sum(axis=1),
        "n_changed": changed.sum(axis=1), "immutable_violations": imm,
        "direction_violations": (delta < -1e-9).sum(axis=1), "identity_violation": ident,
        "plausibility_distance": dist, "plausible": dist <= plaus.q95,
        "robustness": alt_valid.mean(axis=1), "bootstrap_validity": alt_valid[:, boot_cols].mean(axis=1),
        "lr_valid": alt_valid[:, list(alt).index("lr")], "rf_valid": alt_valid[:, list(alt).index("rf")],
        "features_changed": [";".join(f for f, ch in zip(ACTION_FEATURES, row) if ch) for row in changed],
    })
    df["found"] = True if found is None else found
    return df


def summarise(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        d = per[per.method == m]
        if d.empty:
            continue
        v = d[d.valid]
        rows.append({
            "method": m, "label": METHOD_LABELS[m], "n": len(d), "found_rate": d.found.mean(),
            "validity": d.valid.mean(), "mean_new_risk": d.new_risk.mean(),
            "median_effort": d.effort.median(), "median_effort_valid": v.effort.median() if len(v) else None,
            "mean_features_changed": d.n_changed.mean(), "plausible_rate": d.plausible.mean(),
            "median_plausibility_distance": d.plausibility_distance.median(),
            "immutable_violation_rate": (d.immutable_violations > 0).mean(),
            "direction_violation_rate": (d.direction_violations > 0).mean(),
            "identity_violation_rate": d.identity_violation.mean(),
            "robustness": d.robustness.mean(), "robustness_valid_only": v.robustness.mean() if len(v) else None,
            "bootstrap_validity": d.bootstrap_validity.mean(), "lr_validity": d.lr_valid.mean(),
            "rf_validity": d.rf_valid.mean(),
        })
    return pd.DataFrame(rows)


def paired_tests(per: pd.DataFrame) -> pd.DataFrame:
    ours = per[per.method == "ours"].set_index("project_id")
    rows = []
    for m in METHODS[1:]:
        o = per[per.method == m].set_index("project_id")
        if o.empty:
            continue
        o = o.loc[ours.index]
        e = wilcoxon_paired(ours.effort.to_numpy(), o.effort.to_numpy())
        both = (ours.valid & o.valid).to_numpy()
        eb = wilcoxon_paired(ours.effort.to_numpy()[both], o.effort.to_numpy()[both])
        r = wilcoxon_paired(ours.robustness.to_numpy(), o.robustness.to_numpy())
        v = mcnemar_exact(ours.valid.to_numpy(), o.valid.to_numpy())
        rows.append({
            "baseline": m, "n": len(ours),
            "effort_median_diff": e["median_diff"], "effort_p": e["p_value"], "effort_rank_biserial": e["rank_biserial"],
            "n_both_valid": int(both.sum()), "effort_both_valid_median_diff": eb["median_diff"],
            "effort_both_valid_p": eb["p_value"], "effort_both_valid_rank_biserial": eb["rank_biserial"],
            "robustness_median_diff": r["median_diff"], "robustness_p": r["p_value"],
            "robustness_rank_biserial": r["rank_biserial"],
            "validity_ours_only": v["a_only"], "validity_baseline_only": v["b_only"], "validity_mcnemar_p": v["p_value"],
        })
    return pd.DataFrame(rows)


def alternative_models(b, Xtr: pd.DataFrame, ytr: np.ndarray) -> dict:
    """10 bootstrap retrains of the production model + calibrated LR + calibrated RF."""
    method = b.c["calibration"]["chosen"]
    alt = {f"boot_{i}": m for i, m in enumerate(b.c["bootstrap_models"])}
    alt["lr"] = fit_calibrated("lr", method, Xtr, ytr, C.SEED)
    alt["rf"] = fit_calibrated("rf", method, Xtr, ytr, C.SEED)
    return alt


def flagged_test(ctx: Context):
    """Flagged test projects at the production threshold: (frame, ids, stages, records, risks)."""
    b, t = ctx.bundle, ctx.threshold
    p = b.predict_proba(ctx.Xte)
    fl = np.flatnonzero(p >= t)
    Xf = ctx.Xte.iloc[fl].reset_index(drop=True)
    ids = ctx.test["project_id"].iloc[fl].astype(str).tolist()
    stages = Xf["current_stage"].astype(str).tolist()
    records = [_native(r) for r in Xf.to_dict(orient="records")]
    return Xf, ids, stages, records, p[fl]


def run(ctx: Context) -> None:
    t0 = time.perf_counter()
    b = ctx.bundle
    t = ctx.threshold
    Xtr, ytr = features(ctx.train), target(ctx.train)
    Xte = ctx.Xte
    p = b.predict_proba(Xte)
    fl = np.flatnonzero(p >= t)
    Xf = Xte.iloc[fl].reset_index(drop=True)
    ids = ctx.test["project_id"].iloc[fl].astype(str).tolist()
    stages = Xf["current_stage"].astype(str).tolist()
    records = [_native(r) for r in Xf.to_dict(orient="records")]
    risk0 = p[fl]
    eng = b.engine()
    log.info("Advice audit on %d flagged test projects (threshold %.3f)", len(fl), t)

    schemes = {**recourse_runner.WEIGHT_SCHEMES, **recourse_runner.random_schemes(20)}
    rec = recourse_runner.run(b.model, b.c["mad"], Xf, ids, t, schemes, recourse_runner.MARGINS)
    log.info("Recourse search done (%.0fs)", time.perf_counter() - t0)

    cfs: dict[str, list[dict]] = {
        "ours": [r["margin_0.0"]["cf"] for r in rec],
        "ours_margin_0.05": [r["margin_0.05"]["cf"] for r in rec],
        "rule_minimum": [rules.rule_minimum(x, b.c["rule_thresholds"]) for x in records],
        "rule_full": [rules.rule_full(x, b.c["rule_thresholds"]) for x in records],
    }
    grouped, _ = b.explainer.explain(Xf)
    g = actionable_shap(grouped)
    for k in (1, 2, 3):
        cfs[f"shap_top{k}"] = shap_top_k(eng, records, g, k)
    p_tr = b.predict_proba(Xtr)
    cfs["nun"] = nearest_unlike(records, Xtr[p_tr < t].reset_index(drop=True), b.c["mad"])
    dice_ok, dice_info = dice_runner.available()
    found = {}
    if dice_ok:
        d = dice_runner.run(b.model, Xtr, ytr, Xf, ids, t)
        found["dice"] = np.array([r is not None for r in d])
        cfs["dice"] = [r if r is not None else x for r, x in zip(d, records)]
        log.info("DiCE found counterfactuals for %d/%d projects", int(found["dice"].sum()), len(d))
    else:
        log.error("DiCE unavailable: %s", dice_info)
    cfs["maximal"] = [_native(eng.maximal_action(x).iloc[0].to_dict()) for x in records]

    alt = alternative_models(b, Xtr, ytr)
    plaus = Plausibility(Xtr, b.c["mad"])

    per = pd.concat([evaluate(m, cfs[m], records, ids, stages, risk0, b, t, alt, plaus, found.get(m))
                     for m in METHODS if m in cfs], ignore_index=True)
    save_csv("advice_audit_per_project.csv", per)
    summary = summarise(per)
    save_csv("advice_audit_summary.csv", summary)
    tests = paired_tests(per)
    save_csv("advice_tests.csv", tests)

    # ---- our plans in detail (used by fix-first, stability and bottleneck analyses)
    ours = pd.DataFrame([{
        "project_id": r["id"], "stage": s, "district": x["district"], "status": r["margin_0.0"]["status"],
        "valid": r["margin_0.0"]["valid"], "risk": r["margin_0.0"]["original_risk"],
        "new_risk": r["margin_0.0"]["new_risk"], "effort": r["margin_0.0"]["effort"],
        "n_changed": r["margin_0.0"]["n_changed"], "features": ";".join(r["margin_0.0"]["features"]),
    } for r, s, x in zip(rec, stages, records)])
    CFo = pd.DataFrame(cfs["ours"])[C.FEATURES]
    for name, m in alt.items():
        if name.startswith("boot_"):
            ours[f"valid_{name}"] = m.predict_proba(CFo)[:, 1] < t
    top_lever = g.idxmax(axis=1).where(g.max(axis=1) > 0, "none")
    ours["top_shap_lever"] = top_lever.to_numpy()
    save_csv("advice_ours.csv", ours)

    # ---- sensitivity to cost weights
    base_sets = [set(r["margin_0.0"]["features"]) for r in rec]

    def jacc(a: set, c: set) -> float:
        return 1.0 if not a and not c else len(a & c) / len(a | c)

    sens = {}
    cost_rows = []
    for name in schemes:
        sets = [set(r[f"w_{name}"]["features"]) for r in rec]
        cost_rows.append(pd.DataFrame({
            "project_id": ids, "scheme": name, "jaccard": [jacc(a, c) for a, c in zip(base_sets, sets)],
            "identical": [a == c for a, c in zip(base_sets, sets)],
            "valid": [r[f"w_{name}"]["valid"] for r in rec],
            "effort_uniform": [r[f"w_{name}"]["effort_uniform"] for r in rec]}))
        sens[name] = {
            "weights": schemes[name],
            "validity": float(np.mean([r[f"w_{name}"]["valid"] for r in rec])),
            "mean_jaccard_vs_uniform": float(np.mean([jacc(a, c) for a, c in zip(base_sets, sets)])),
            "share_identical_action_set": float(np.mean([a == c for a, c in zip(base_sets, sets)])),
            "median_effort_uniform_units": float(np.median([r[f"w_{name}"]["effort_uniform"] for r in rec])),
            "feature_usage": {f: float(np.mean([f in s for s in sets])) for f in ACTION_FEATURES},
        }
    save_csv("advice_cost_per_project.csv", pd.concat(cost_rows, ignore_index=True))
    rnd = [v for k, v in sens.items() if k.startswith("random_")]
    save_json("advice_cost_sensitivity.json", {
        "uniform": {"validity": float(np.mean([r["margin_0.0"]["valid"] for r in rec])),
                    "median_effort": float(np.median([r["margin_0.0"]["effort"] for r in rec])),
                    "feature_usage": {f: float(np.mean([f in s for s in base_sets])) for f in ACTION_FEATURES}},
        "schemes": {k: v for k, v in sens.items() if not k.startswith("random_")},
        "random_weights_summary": {
            "n_draws": len(rnd), "weight_range": [0.5, 2.0],
            "mean_jaccard_mean": float(np.mean([v["mean_jaccard_vs_uniform"] for v in rnd])),
            "mean_jaccard_min": float(np.min([v["mean_jaccard_vs_uniform"] for v in rnd])),
            "share_identical_mean": float(np.mean([v["share_identical_action_set"] for v in rnd])),
            "validity_mean": float(np.mean([v["validity"] for v in rnd])),
        },
        "random_draws": {k: v for k, v in sens.items() if k.startswith("random_")},
    })

    # ---- sensitivity to the safety margin
    rows, per_margin = [], []
    boot = {k: v for k, v in alt.items() if k.startswith("boot_")}
    for mgn in recourse_runner.MARGINS:
        res = [r[f"margin_{mgn}"] for r in rec]
        CFm = pd.DataFrame([r["cf"] for r in res])[C.FEATURES]
        bv = np.column_stack([m.predict_proba(CFm)[:, 1] < t for m in boot.values()]).mean(axis=1)
        per_margin.append(pd.DataFrame({
            "margin": mgn, "project_id": ids, "status": [r["status"] for r in res],
            "valid": [r["new_risk"] < t for r in res], "bootstrap_validity": bv,
            "effort": [r["effort"] for r in res], "n_changed": [r["n_changed"] for r in res]}))
        rows.append({"margin": mgn, "found_rate": float(np.mean([r["status"] == "found" for r in res])),
                     "validity_production": float(np.mean([r["new_risk"] < t for r in res])),
                     "bootstrap_validity": float(bv.mean()),
                     "share_stable_badge": float((bv >= 0.9).mean()),
                     "median_effort": float(np.median([r["effort"] for r in res])),
                     "mean_features_changed": float(np.mean([r["n_changed"] for r in res]))})
    save_csv("advice_margin_sensitivity.csv", pd.DataFrame(rows))
    save_csv("advice_margin_per_project.csv", pd.concat(per_margin, ignore_index=True))

    save_json("advice_audit.json", {
        "n_flagged_test_projects": int(len(fl)), "n_test": int(len(Xte)), "threshold": t,
        "plausibility_q95_training": plaus.q95,
        "alternative_models": list(alt), "dice": {"available": dice_ok, "info": dice_info},
        "summary": summary.to_dict(orient="records"), "paired_tests": tests.to_dict(orient="records"),
        "old_rule_advice_clears_threshold": {
            "rule_minimum": float(per[per.method == "rule_minimum"].valid.mean()),
            "rule_full": float(per[per.method == "rule_full"].valid.mean()),
        },
        "ours_status_counts": ours.status.value_counts().to_dict(),
        "runtime_seconds": time.perf_counter() - t0,
    })
