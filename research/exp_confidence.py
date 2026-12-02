"""Bootstrap 95% confidence intervals (1,000 resamples of the evaluated projects).

Each quantity is resampled over the projects it was evaluated on: the test
split for model metrics and conformal coverage, the flagged test projects for
advice, fix-first and bottleneck quantities. Paired comparisons reuse the same
resamples for both arms. CV-fold summaries (mean ± s.d.) are not project
resamples; for those tables the test-split metric of a model fitted on the
training split is bootstrapped instead.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as st
from sklearn.metrics import average_precision_score, roc_auc_score

from bhoomiguard import config as C
from bhoomiguard.conformal import SplitConformal
from bhoomiguard.data import features, target
from bhoomiguard.decision import expected_cost
from bhoomiguard.metrics import ece
from bhoomiguard.models import BENCHMARK_MODELS, make_pipeline
from bhoomiguard.prioritise import Item, select
from bhoomiguard.recourse import ACTION_FEATURES

from .bootstrap import N_RESAMPLES, interval, resample_indices
from .common import RESULTS, Context, load_json, save_json
from .exp_fixfirst import CAPACITIES
from .exp_generalisation import ABLATIONS
from .exp_production import ALPHAS

log = logging.getLogger(__name__)
BUDGET_SHARES = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def _r(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def _auc(y, p):
    return roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan


def _brier(y, p):
    return float(np.mean((p - y) ** 2))


def model_metrics(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> dict:
    """AUC, PR-AUC, Brier and ECE with CIs on one shared set of resamples."""
    out = {}
    for name, f in (("auc", _auc), ("pr_auc", average_precision_score), ("brier", _brier), ("ece", ece)):
        out[name] = interval(f(y, p), np.array([f(y[i], p[i]) for i in idx]))
    return out


def paired_auc_diff(y, pa, pb, idx) -> dict:
    return interval(_auc(y, pa) - _auc(y, pb), np.array([_auc(y[i], pa[i]) - _auc(y[i], pb[i]) for i in idx]))


def _fit_predict(name: str, feats: list[str] | None, Xtr, ytr, Xte) -> np.ndarray:
    return make_pipeline(name, C.SEED, feats).fit(Xtr[feats or C.FEATURES], ytr).predict_proba(Xte[feats or C.FEATURES])[:, 1]


def mean_ci(x: np.ndarray, idx: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    return interval(x.mean(), x[idx].mean(axis=1))


def median_ci(x: np.ndarray, idx: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    return interval(np.median(x), np.median(x[idx], axis=1))


def run(ctx: Context) -> None:
    t0 = time.perf_counter()
    out: dict = {"n_resamples": N_RESAMPLES, "level": 0.95, "method": "percentile bootstrap", "seed": C.SEED}
    b = ctx.bundle
    Xtr, ytr, Xte = features(ctx.train), target(ctx.train), ctx.Xte

    # ---------------- model metrics on the test split
    tp = _r("test_predictions.csv")
    y = tp.y.to_numpy()
    idx_t = resample_indices(len(y))
    out["test_split"] = {"n": int(len(y)), "production": model_metrics(y, tp.p_production.to_numpy(), idx_t),
                         "calibration_variants": {c[2:]: model_metrics(y, tp[c].to_numpy(), idx_t)
                                                  for c in tp.columns if c.startswith("p_") and c != "p_production"}}
    log.info("CI: model metrics done")
    names = list(BENCHMARK_MODELS)
    preds = Parallel(n_jobs=-1)(delayed(_fit_predict)(m, None, Xtr, ytr, Xte) for m in names)
    sel = load_json("cv_benchmark.json")["selected_model"]
    pm = dict(zip(names, preds))
    out["benchmark_test"] = {
        "note": "each model fitted once on the training split, scored on the test split",
        "models": {m: model_metrics(y, pm[m], idx_t) for m in names},
        "auc_diff_selected_minus_other": {m: paired_auc_diff(y, pm[sel], pm[m], idx_t) for m in names if m != sel},
    }
    ab_preds = Parallel(n_jobs=-1)(delayed(_fit_predict)(b.c["model_name"], f, Xtr, ytr, Xte) for f in ABLATIONS.values())
    ap = dict(zip(ABLATIONS, ab_preds))
    out["feature_ablation_test"] = {
        "models": {a: model_metrics(y, ap[a], idx_t) for a in ABLATIONS},
        "auc_diff_full_minus": {a: paired_auc_diff(y, ap["full"], ap[a], idx_t) for a in ABLATIONS if a != "full"},
    }
    mono = _r("monotone_per_project.csv")
    out["monotone"] = {}
    for m, g in mono.groupby("model", sort=False):
        g = g.reset_index(drop=True)
        v, n = g.violations.to_numpy(float), g.moves.to_numpy(float)
        out["monotone"][m] = {**model_metrics(g.y.to_numpy(), g.p.to_numpy(), idx_t),
                              "violation_rate": interval(v.sum() / n.sum(), v[idx_t].sum(1) / n[idx_t].sum(1))}
    log.info("CI: benchmark, ablation, monotone done")

    # ---------------- conformal and decision layer (test split)
    p = tp.p_production.to_numpy()
    out["conformal"] = {}
    for a in ALPHAS:
        cp = SplitConformal.fit(b.c["val_p"], b.c["val_y"], a)
        has0, has1 = cp.sets(p)
        cov = np.where(y == 1, has1, has0).astype(float)
        both = (has0 & has1).astype(float)
        size = has0.astype(float) + has1.astype(float)
        d = y == 1
        out["conformal"][f"{a:.2f}"] = {
            "coverage": mean_ci(cov, idx_t), "share_uncertain": mean_ci(both, idx_t), "mean_set_size": mean_ci(size, idx_t),
            "coverage_delayed": interval(cov[d].mean(), np.array([cov[i][d[i]].mean() for i in idx_t])),
            "coverage_not_delayed": interval(cov[~d].mean(), np.array([cov[i][~d[i]].mean() for i in idx_t])),
        }
    thr = _r("threshold_by_cost_ratio.csv")
    out["decision"] = {}
    for r in thr.itertuples():
        pred = p >= r.threshold_tuned

        def rec(i, pred=pred):
            yy, pp = y[i], pred[i]
            return (pp & (yy == 1)).sum() / max((yy == 1).sum(), 1)

        def prec(i, pred=pred):
            yy, pp = y[i], pred[i]
            return (pp & (yy == 1)).sum() / max(pp.sum(), 1)

        out["decision"][f"{r.cost_ratio:g}"] = {
            "threshold": float(r.threshold_tuned),
            "recall": interval(rec(np.arange(len(y))), np.array([rec(i) for i in idx_t])),
            "precision": interval(prec(np.arange(len(y))), np.array([prec(i) for i in idx_t])),
            "flag_rate": mean_ci(pred.astype(float), idx_t),
            "test_cost": interval(expected_cost(y, p, r.threshold_tuned, r.cost_ratio),
                                  np.array([expected_cost(y[i], p[i], r.threshold_tuned, r.cost_ratio) for i in idx_t])),
        }
    log.info("CI: conformal, decision done")

    # ---------------- advice audit (flagged test projects)
    per = _r("advice_audit_per_project.csv")
    ours = per[per.method == "ours"].reset_index(drop=True)
    pid = ours.project_id.to_numpy()
    idx_f = resample_indices(len(pid))
    out["advice"] = {"n": int(len(pid)), "methods": {}, "ours_minus_baseline": {}}
    base = {m: g.set_index("project_id").loc[pid].reset_index() for m, g in per.groupby("method")}
    for m, g in base.items():
        out["advice"]["methods"][m] = {
            "validity": mean_ci(g.valid.to_numpy(float), idx_f), "median_effort": median_ci(g.effort.to_numpy(), idx_f),
            "robustness": mean_ci(g.robustness.to_numpy(), idx_f), "plausible_rate": mean_ci(g.plausible.to_numpy(float), idx_f),
            "mean_features_changed": mean_ci(g.n_changed.to_numpy(), idx_f),
            "immutable_violation_rate": mean_ci((g.immutable_violations > 0).to_numpy(float), idx_f),
            "direction_violation_rate": mean_ci((g.direction_violations > 0).to_numpy(float), idx_f),
        }
    o = base["ours"]
    for m, g in base.items():
        if m == "ours":
            continue
        out["advice"]["ours_minus_baseline"][m] = {
            "median_effort_diff": median_ci(o.effort.to_numpy() - g.effort.to_numpy(), idx_f),
            "mean_robustness_diff": mean_ci(o.robustness.to_numpy() - g.robustness.to_numpy(), idx_f),
            "validity_diff": mean_ci(o.valid.to_numpy(float) - g.valid.to_numpy(float), idx_f),
        }
    adv = _r("advice_ours.csv")
    risk, eff = adv.risk.to_numpy(), adv.effort.to_numpy()
    rho = lambda i: st.spearmanr(risk[i], eff[i]).statistic  # noqa: E731
    out["risk_effort_spearman"] = interval(rho(np.arange(len(risk))), np.array([rho(i) for i in idx_f]))
    mg = _r("advice_margin_per_project.csv")
    out["margin"] = {}
    for m, g in mg.groupby("margin"):
        g = g.set_index("project_id").loc[pid]
        out["margin"][f"{m:g}"] = {"bootstrap_validity": mean_ci(g.bootstrap_validity.to_numpy(), idx_f),
                                   "share_stable_badge": mean_ci((g.bootstrap_validity >= 0.9).to_numpy(float), idx_f),
                                   "median_effort": median_ci(g.effort.to_numpy(), idx_f),
                                   "found_rate": mean_ci((g.status == "found").to_numpy(float), idx_f)}
    cw = _r("advice_cost_per_project.csv")
    out["cost_weights"] = {}
    rnd = []
    for s, g in cw.groupby("scheme"):
        g = g.set_index("project_id").loc[pid]
        if s.startswith("random_"):
            rnd.append(g.jaccard.to_numpy())
            continue
        out["cost_weights"][s] = {"mean_jaccard": mean_ci(g.jaccard.to_numpy(), idx_f),
                                  "share_identical": mean_ci(g.identical.to_numpy(float), idx_f),
                                  "validity": mean_ci(g.valid.to_numpy(float), idx_f)}
    if rnd:
        R = np.vstack(rnd).mean(axis=0)  # per-project mean Jaccard over random draws
        out["cost_weights"]["random_mean"] = {"mean_jaccard": mean_ci(R, idx_f)}
    log.info("CI: advice done")

    # ---------------- fix-first gain over risk-only
    adv_idx = adv.set_index("project_id").loc[pid].reset_index()
    r0, r1, ef, va = (adv_idx[c].to_numpy() for c in ("risk", "new_risk", "effort", "valid"))

    def ff(ii: np.ndarray) -> dict[str, float]:
        items = [Item(f"{k}_{j}", r0[j], r1[j], ef[j], bool(va[j])) for k, j in enumerate(ii)]
        tot = float(ef[ii].sum())
        res = {}
        for n in CAPACITIES:
            res[f"N={n}"] = select(items, n, None, "fix_first")["expected_delays_averted"] - \
                select(items, n, None, "risk_only")["expected_delays_averted"]
        for s in BUDGET_SHARES:
            E = s * tot
            res[f"budget={s:g}"] = select(items, len(items), E, "fix_first")["expected_delays_averted"] - \
                select(items, len(items), E, "risk_only")["expected_delays_averted"]
        return res

    point = ff(np.arange(len(pid)))
    samples = [ff(i) for i in idx_f]
    out["fixfirst_gain_over_risk_only"] = {
        "definition": "fix-first minus risk-only model-estimated delays averted (budget = share of the resample's total effort)",
        **{k: interval(point[k], np.array([s[k] for s in samples])) for k in point},
    }
    log.info("CI: fix-first done")

    # ---------------- stability, bottlenecks
    stp = _r("stability_per_project.csv")
    t1 = stp[[c for c in stp.columns if c.startswith("top1_agree_")]].to_numpy(float).mean(axis=1)
    lv = stp[[c for c in stp.columns if c.startswith("lever_agree_")]].to_numpy(float).mean(axis=1)
    fl = stp.flagged.to_numpy(bool)
    av = adv_idx[[c for c in adv_idx.columns if c.startswith("valid_boot_")]].to_numpy(float).mean(axis=1)
    found = (adv_idx.status == "found").to_numpy()
    out["stability"] = {
        "top1_agreement_all": mean_ci(t1, idx_t),
        "top1_agreement_flagged": mean_ci(t1[fl], resample_indices(int(fl.sum()))),
        "top_actionable_lever_agreement_flagged": mean_ci(lv[fl], resample_indices(int(fl.sum()))),
        "advice_valid_share_found_only": mean_ci(av[found], resample_indices(int(found.sum()))),
    }
    feats = adv_idx.features.fillna("").str.split(";")
    out["bottlenecks"] = {f: mean_ci(feats.apply(lambda xs, f=f: f in xs).to_numpy(float), idx_f) for f in ACTION_FEATURES}

    # ---------------- recourse ablation and runtime (if present)
    ab = RESULTS / "ablation_recourse_per_project.csv"
    if ab.is_file():
        abd = pd.read_csv(ab)
        out["recourse_ablation"] = {}
        for v, g in abd.groupby("method", sort=False):
            g = g.set_index("project_id").loc[pid]
            out["recourse_ablation"][v] = {
                "validity": mean_ci(g.valid.to_numpy(float), idx_f), "median_effort": median_ci(g.effort.to_numpy(), idx_f),
                "plausible_rate": mean_ci(g.plausible.to_numpy(float), idx_f),
                "immutable_violation_rate": mean_ci((g.immutable_violations > 0).to_numpy(float), idx_f),
                "robustness": mean_ci(g.robustness.to_numpy(), idx_f),
            }
    sp = RESULTS / "ablation_recourse_sampled_per_project.csv"
    if sp.is_file():
        spd = pd.read_csv(sp)
        out["recourse_ablation_sampled"] = {}
        for v, g in spd.groupby("method", sort=False):
            g = g.reset_index(drop=True)
            ii = resample_indices(len(g))
            out["recourse_ablation_sampled"][v] = {
                "validity": mean_ci(g.valid.to_numpy(float), ii), "median_effort": median_ci(g.effort.to_numpy(), ii),
                "plausible_rate": mean_ci(g.plausible.to_numpy(float), ii),
                "immutable_violation_rate": mean_ci((g.immutable_violations > 0).to_numpy(float), ii),
                "robustness": mean_ci(g.robustness.to_numpy(), ii),
            }
    rt = RESULTS / "runtime_per_project.csv"
    if rt.is_file():
        rtd = pd.read_csv(rt)
        idx_r = resample_indices(len(rtd))
        out["runtime"] = {m: {"mean_seconds": mean_ci(rtd[m].to_numpy(), idx_r),
                              "median_seconds": median_ci(rtd[m].to_numpy(), idx_r)}
                          for m in rtd.columns if m != "project_id"}
    out["runtime_seconds"] = time.perf_counter() - t0
    save_json("confidence_intervals.json", out)
