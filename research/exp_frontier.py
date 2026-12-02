"""E14 - effort-robustness frontier of our recourse over the safety margin.

Our recourse is re-run on every flagged test project at each margin in
``MARGINS`` and the advised project is scored under the SAME 12 alternative
models as the advice audit (10 bootstrap retrains of the production model,
calibrated LR, calibrated RF). Baselines (DiCE, NUN, SHAP top-k, rule-minimum,
rule-full, maximal action) are read unchanged from
``advice_audit_per_project.csv``. CIs: percentile bootstrap, 1,000 resamples of
the flagged projects (seed 42), in the same project order as the advice CIs.

Margins 0 and 0.05 duplicate the audit's ``ours`` and ``ours_margin_0.05``
rows, which serves as a reproducibility check (stored in ``frontier.json``).
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from bhoomiguard import config as C
from bhoomiguard.data import features, target
from bhoomiguard.recourse import ACTION_FEATURES, DIRECTIONS

from . import recourse_runner
from .bootstrap import N_RESAMPLES, interval, resample_indices
from .common import RESULTS, Context, save_csv, save_json
from .exp_advice import METHOD_LABELS, alternative_models, flagged_test

log = logging.getLogger(__name__)
MARGINS = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20]
BASELINES = ["dice", "nun", "shap_top1", "shap_top2", "shap_top3", "rule_minimum", "rule_full", "maximal"]
REFERENCE = "dice"


def _mean_ci(x: np.ndarray, idx: np.ndarray) -> dict:
    return interval(x.mean(), x[idx].mean(axis=1))


def _median_ci(x: np.ndarray, idx: np.ndarray) -> dict:
    return interval(np.median(x), np.median(x[idx], axis=1))


def _point(x: np.ndarray, valid: np.ndarray, rob: np.ndarray, found: np.ndarray, idx: np.ndarray) -> dict:
    return {"median_effort": _median_ci(x, idx), "robustness": _mean_ci(rob, idx),
            "validity": _mean_ci(valid.astype(float), idx), "found_rate": float(found.mean())}


def run(ctx: Context) -> None:
    t0 = time.perf_counter()
    b, t = ctx.bundle, ctx.threshold
    Xf, ids, stages, records, risk0 = flagged_test(ctx)
    log.info("Frontier: %d flagged test projects, margins %s", len(ids), MARGINS)
    rec = recourse_runner.run(b.model, b.c["mad"], Xf, ids, t, {}, MARGINS)
    alt = alternative_models(b, features(ctx.train), target(ctx.train))
    mad = np.array([b.c["mad"][f] for f in ACTION_FEATURES])
    X0 = pd.DataFrame(records)[C.FEATURES]

    rows = []
    for m in MARGINS:
        res = [r[f"margin_{m}"] for r in rec]
        CF = pd.DataFrame([r["cf"] for r in res])[C.FEATURES]
        for c in C.CATEGORICAL:
            CF[c] = CF[c].astype(str)
        av = np.column_stack([mm.predict_proba(CF)[:, 1] < t for mm in alt.values()])
        delta = (CF[ACTION_FEATURES].to_numpy(float) - X0[ACTION_FEATURES].to_numpy(float)) * DIRECTIONS
        rows.append(pd.DataFrame({
            "margin": m, "project_id": ids, "stage": stages, "risk": risk0,
            "status": [r["status"] for r in res], "new_risk": b.predict_proba(CF),
            "effort": (np.abs(delta) / mad).sum(axis=1), "n_changed": [r["n_changed"] for r in res],
            "robustness": av.mean(axis=1),
            "bootstrap_validity": av[:, [i for i, n in enumerate(alt) if n.startswith("boot_")]].mean(axis=1),
        }))
    per = pd.concat(rows, ignore_index=True)
    per["valid"] = per.new_risk < t
    save_csv("frontier_per_project.csv", per)

    # Same project order and resamples as the advice CIs in exp_confidence.
    audit = pd.read_csv(RESULTS / "advice_audit_per_project.csv")
    pid = audit[audit.method == "ours"].project_id.astype(str).to_numpy()
    idx = resample_indices(len(pid))
    base = {m: g.assign(project_id=g.project_id.astype(str)).set_index("project_id").loc[pid]
            for m, g in audit.groupby("method")}
    ref_rob = base[REFERENCE].robustness.to_numpy()

    ours = []
    for m in MARGINS:
        g = per[per.margin == m].set_index("project_id").loc[pid]
        rob = g.robustness.to_numpy()
        d = rob - ref_rob
        ours.append({"margin": m, **_point(g.effort.to_numpy(), g.valid.to_numpy(), rob,
                                           (g.status == "found").to_numpy(), idx),
                     "mean_features_changed": float(g.n_changed.mean()),
                     "bootstrap_validity": float(g.bootstrap_validity.mean()),
                     f"robustness_minus_{REFERENCE}": _mean_ci(d, idx)})
    baselines = []
    for m in BASELINES:
        g = base[m]
        found = g.found.to_numpy(bool) if "found" in g else np.ones(len(g), bool)
        baselines.append({"method": m, "label": METHOD_LABELS[m],
                          **_point(g.effort.to_numpy(), g.valid.to_numpy(bool), g.robustness.to_numpy(), found, idx)})

    # Reproducibility check against the finished advice audit.
    repro = {}
    for m, key in ((0.0, "ours"), (0.05, "ours_margin_0.05")):
        g = per[per.margin == m].set_index("project_id").loc[pid]
        a = base[key]
        repro[key] = {"margin": m, "max_abs_robustness_diff": float(np.abs(g.robustness.to_numpy() - a.robustness.to_numpy()).max()),
                      "max_abs_effort_diff": float(np.abs(g.effort.to_numpy() - a.effort.to_numpy()).max())}

    ref = next(x for x in baselines if x["method"] == REFERENCE)
    match = next((o for o in ours if o["robustness"]["estimate"] >= ref["robustness"]["estimate"]), None)
    save_json("frontier.json", {
        "n_projects": int(len(pid)), "threshold": t, "margins": MARGINS, "alternative_models": list(alt),
        "ci": {"method": "percentile bootstrap", "n_resamples": N_RESAMPLES, "level": 0.95, "seed": C.SEED},
        "effort_definition": "MAD-scaled L1 over actionable features (as in the advice audit)",
        "robustness_definition": "share of the 12 alternative models under which the advised project is below the threshold",
        "ours": ours, "baselines": baselines, "reference": REFERENCE,
        "smallest_margin_matching_reference": None if match is None else {
            "rule": f"smallest margin whose mean robustness point estimate >= {REFERENCE}'s",
            "margin": match["margin"], "robustness": match["robustness"], "median_effort": match["median_effort"],
            f"{REFERENCE}_robustness": ref["robustness"], f"{REFERENCE}_median_effort": ref["median_effort"],
            f"robustness_minus_{REFERENCE}": match[f"robustness_minus_{REFERENCE}"],
        },
        "reproduces_advice_audit": repro,
        "runtime_seconds": time.perf_counter() - t0,
    })
