"""Paper figures (PNG + PDF), drawn only from files in ``results/``."""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bhoomiguard import config as C  # noqa: E402
from bhoomiguard.models import MODEL_LABELS  # noqa: E402

from .common import FIGURES, RESULTS  # noqa: E402

log = logging.getLogger(__name__)
# Reference palette (validated categorical order; slots 1-3 are all-pairs safe).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, LIGHT_GRAY = "#8c8b86", "#c9c8c2"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": LIGHT_GRAY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def _pct(v: float) -> str:
    """Percent label that never rounds a non-perfect value up to 100%."""
    return f"{v:.1%}" if 0.995 <= v < 1 else f"{v:.0%}"


def _r(name: str):
    p = RESULTS / name
    return json.loads(p.read_text()) if name.endswith(".json") else pd.read_csv(p)


def _save(fig, name: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    log.info("figure %s", name)


def auc_benchmark() -> None:
    s = pd.DataFrame(_r("cv_benchmark.json")["summary"]).sort_values("auc_mean")
    sel = _r("cv_benchmark.json")["selected_model"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, metric, title in ((axes[0], "auc", "ROC-AUC (higher is better)"), (axes[1], "brier", "Brier score (lower is better)")):
        for i, r in enumerate(s.itertuples()):
            c = BLUE if r.model == sel else GRAY
            ax.errorbar(getattr(r, f"{metric}_mean"), i, xerr=getattr(r, f"{metric}_std"), fmt="o", color=c,
                        ms=5, capsize=2.5, elinewidth=1.2)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(s)), [MODEL_LABELS[m] for m in s.model])
    axes[0].set_xlabel("mean ± s.d. over 5×3 CV folds")
    axes[1].set_xlabel("mean ± s.d. over 5×3 CV folds")
    _save(fig, "auc_benchmark")


def calibration_curve() -> None:
    rel = _r("reliability.csv")
    chosen = _r("calibration.json")["chosen"]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=LIGHT_GRAY, lw=1.2, ls="--", label="Perfect calibration")
    for v, c, lab in (("uncalibrated", GRAY, "Uncalibrated"), (chosen, BLUE, f"Calibrated ({chosen})")):
        d = rel[(rel.variant == v) & (rel["count"] > 0)]
        ax.plot(d.mean_predicted, d.observed_rate, marker="o", ms=5, color=c, label=lab)
    ax.set_xlabel("Mean predicted delay probability")
    ax.set_ylabel("Observed delay rate (test)")
    ax.set_title("Reliability diagram (10 bins)", loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=7.5)
    _save(fig, "calibration_curve")


def conformal_coverage() -> None:
    d = _r("conformal_alpha.csv").sort_values("target_coverage")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axes[0]
    ax.plot([0.65, 1], [0.65, 1], color=LIGHT_GRAY, ls="--", lw=1.2, label="Nominal")
    ax.plot(d.target_coverage, d.coverage, marker="o", ms=5, color=BLUE, label="All test projects")
    ax.plot(d.target_coverage, d.coverage_delayed, marker="s", ms=5, color=ORANGE, label="Delayed only")
    ax.plot(d.target_coverage, d.coverage_not_delayed, marker="^", ms=5, color=AQUA, label="Not delayed only")
    ax.set_xlabel("Target coverage (1 − α)")
    ax.set_ylabel("Empirical coverage (test)")
    ax.set_title("Split-conformal coverage", loc="left")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.plot(d.target_coverage, d.share_uncertain_both, marker="o", ms=5, color=BLUE)
    ax.set_xlabel("Target coverage (1 − α)")
    ax.set_ylabel("Share labelled 'uncertain'")
    ax.set_title("Price of coverage", loc="left")
    _save(fig, "conformal_coverage")


def decision_curve() -> None:
    d = _r("decision_curve.csv")
    t = _r("decision.json")["default_threshold"]["threshold"]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.plot(d.threshold, d.net_benefit_model, color=BLUE, label="Model")
    ax.plot(d.threshold, d.net_benefit_all, color=GRAY, label="Flag all")
    ax.plot(d.threshold, d.net_benefit_none, color=LIGHT_GRAY, label="Flag none")
    ax.axvline(t, color=INK2, lw=1, ls=":")
    ax.annotate(f"default threshold {t:.3f}", (t, ax.get_ylim()[1] * 0.92), xytext=(4, 0),
                textcoords="offset points", fontsize=7, color=INK2)
    ax.set_ylim(-0.05, max(d.net_benefit_model.max(), d.net_benefit_all.max()) * 1.1)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit (test)")
    ax.set_title("Decision curve", loc="left")
    ax.legend()
    _save(fig, "decision_curve")


def tier_delay_rate() -> None:
    d = _r("tier_rates.csv")
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    x = np.arange(len(d))
    ax.bar(x, d.observed_delay_rate, color=[SEQ[1], SEQ[2], SEQ[3], SEQ[4]], width=0.6)
    ax.errorbar(x, d.observed_delay_rate, yerr=[d.observed_delay_rate - d.ci_low, d.ci_high - d.observed_delay_rate],
                fmt="none", ecolor=INK, capsize=3, elinewidth=1)
    for i, r in d.iterrows():
        ax.text(i, r.ci_high + 0.02, f"{r.observed_delay_rate:.0%}\nn={r.n}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x, d.tier)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Observed delay rate (test, 95% CI)")
    ax.set_title("Risk tiers (tuned on validation)", loc="left")
    ax.grid(axis="x", visible=False)
    _save(fig, "tier_delay_rate")


def _methods_frame() -> pd.DataFrame:
    return _r("advice_audit_summary.csv")


def advice_validity_effort() -> None:
    s = _methods_frame()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    y = np.arange(len(s))[::-1]
    colors = [BLUE if m.startswith("ours") else GRAY for m in s.method]
    axes[0].barh(y, s.validity, color=colors, height=0.6)
    for yy, v in zip(y, s.validity):
        axes[0].text(v + 0.01, yy, _pct(v), va="center", fontsize=7, color=INK2)
    axes[0].set_xlim(0, 1.15)
    axes[0].set_xlabel("Validity (risk below threshold)")
    axes[0].set_title("Does the advice clear the threshold?", loc="left")
    axes[1].barh(y, s.median_effort, color=colors, height=0.6)
    for yy, v in zip(y, s.median_effort):
        axes[1].text(v * 1.02 + 0.05, yy, f"{v:.2f}", va="center", fontsize=7, color=INK2)
    axes[1].set_xlabel("Median effort (MAD-scaled L1)")
    axes[1].set_title("At what effort?", loc="left")
    axes[0].set_yticks(y, s.label)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    _save(fig, "advice_validity_effort")


def risk_vs_effort() -> None:
    d = _r("advice_ours.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    for status, c, lab in (("found", BLUE, "Valid plan found"), ("infeasible", ORANGE, "No feasible plan (best effort)")):
        m = d.status == status
        ax.scatter(d.risk[m], d.effort[m], s=10, color=c, alpha=0.55, edgecolor="white", linewidth=0.3,
                   label=f"{lab} (n={int(m.sum())})")
    ax.set_xlabel("Original model-estimated risk")
    ax.set_ylabel("Effort of minimal plan (MAD-scaled L1)")
    ax.set_title("Higher risk needs more effort", loc="left")
    ax.legend(fontsize=7)
    _save(fig, "risk_vs_effort")


def robustness() -> None:
    s = _methods_frame()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    y = np.arange(len(s))[::-1]
    colors = [BLUE if m.startswith("ours") else GRAY for m in s.method]
    ax.barh(y, s.robustness, color=colors, height=0.6)
    for yy, v in zip(y, s.robustness):
        ax.text(v + 0.01, yy, _pct(v), va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, s.label)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Mean share of 12 alternative models under which advice stays valid")
    ax.set_title("Robustness (10 bootstrap retrains + LR + RF)", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, "robustness")


def stability() -> None:
    d = _r("stability.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    x = d.bootstrap.to_numpy()
    axes[0].bar(x, d.top1_agreement_all, color=BLUE, width=0.65)
    axes[0].set_title("Top-1 SHAP feature agreement", loc="left")
    axes[0].set_xlabel("Bootstrap retrain")
    axes[0].set_ylabel("Share of test projects")
    axes[1].bar(x, d.advice_valid_share_found_only, color=BLUE, width=0.65)
    axes[1].set_title("Advice still valid after retrain", loc="left")
    axes[1].set_xlabel("Bootstrap retrain")
    for ax, col in ((axes[0], d.top1_agreement_all), (axes[1], d.advice_valid_share_found_only)):
        ax.axhline(col.mean(), color=INK2, lw=1, ls=":")
        ax.text(x[-1] + 0.4, col.mean(), f"mean {col.mean():.0%}", fontsize=7, color=INK2, va="bottom", ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(x)
        ax.grid(axis="x", visible=False)
    _save(fig, "stability")


def shap_summary() -> None:
    sv = _r("shap_values_test.csv")
    feats = [f for f in C.FEATURES]
    order = sv[feats].abs().mean().sort_values().index.tolist()
    from bhoomiguard.data import load_dataset, split_indices
    df = load_dataset()
    test = df.iloc[split_indices(df).test].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    rng = np.random.default_rng(C.SEED)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", [SEQ[0], SEQ[4]])
    for i, f in enumerate(order):
        v = sv[f].to_numpy()
        jitter = rng.uniform(-0.28, 0.28, len(v))
        if f in C.CATEGORICAL:
            ax.scatter(v, i + jitter, s=3, color=GRAY, alpha=0.5, linewidth=0)
        else:
            fv = test[f].to_numpy(float)
            lo, hi = np.quantile(fv, [0.05, 0.95])
            ax.scatter(v, i + jitter, s=3, c=np.clip((fv - lo) / (hi - lo + 1e-12), 0, 1), cmap=cmap,
                       alpha=0.7, linewidth=0)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(order)), [C.LABELS[f] for f in order])
    ax.set_xlabel("SHAP value (log-odds contribution to delay risk)")
    ax.set_title("SHAP summary, production model (test split)", loc="left")
    ax.grid(axis="y", visible=False)
    sm = matplotlib.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Feature value (gray = categorical)", fontsize=7)
    _save(fig, "shap_summary")


def fixfirst_curve() -> None:
    d = _r("fixfirst_curve.csv")
    e = _r("fixfirst_effort_budget.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for strat, c, lab, ls in (("fix_first", BLUE, "Fix-first (gain per effort)", "-"),
                              ("risk_only", ORANGE, "Risk-only", "-"),
                              ("random_mean", GRAY, "Random (mean of 200)", "--")):
        g = d[d.strategy == strat]
        axes[0].plot(g.capacity, g.expected_delays_averted, color=c, ls=ls, label=lab)
    axes[0].set_xlabel("Capacity N (number of projects acted on)")
    axes[0].set_ylabel("Model-estimated delays averted")
    axes[0].set_title("Delays averted vs project capacity", loc="left")
    axes[0].legend(fontsize=7)
    axes[1].plot(e.budget_share_of_total * 100, e.fix_first_averted, marker="o", ms=5, color=BLUE, label="Fix-first")
    axes[1].plot(e.budget_share_of_total * 100, e.risk_only_averted, marker="s", ms=5, color=ORANGE, label="Risk-only")
    axes[1].set_xlabel("Effort budget (% of effort to fix every flagged project)")
    axes[1].set_ylabel("Model-estimated delays averted")
    axes[1].set_title("Delays averted under an effort budget", loc="left")
    axes[1].legend(fontsize=7)
    _save(fig, "fixfirst_curve")


def fixfirst_capacity() -> None:
    d = _r("fixfirst_curve.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for strat, c, lab, ls in (("fix_first", BLUE, "Fix-first", "-"), ("risk_only", ORANGE, "Risk-only", "-"),
                              ("random_mean", GRAY, "Random (mean)", "--")):
        g = d[d.strategy == strat]
        ax.plot(g.capacity, g.expected_delays_averted, color=c, ls=ls, label=lab)
    ax.set_xlabel("Officer capacity N")
    ax.set_ylabel("Model-estimated delays averted")
    ax.set_title("Delays averted vs capacity", loc="left")
    ax.legend(fontsize=7)
    _save(fig, "fixfirst_capacity")


def learning_curve() -> None:
    d = _r("learning_curve.csv")
    d = d[d.metric == "roc_auc"]
    sel = _r("cv_benchmark.json")["selected_model"]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for m, c in ((sel, BLUE), ("lr", ORANGE)):
        g = d[d.model == m]
        if g.empty:
            continue
        ax.plot(g.train_size, g.val_mean, marker="o", ms=5, color=c, label=f"{MODEL_LABELS[m]} (validation)")
        ax.fill_between(g.train_size, g.val_mean - g.val_std, g.val_mean + g.val_std, color=c, alpha=0.15, lw=0)
        ax.plot(g.train_size, g.train_mean, color=c, ls="--", lw=1.2, label=f"{MODEL_LABELS[m]} (training)")
    ax.set_xlabel("Training projects")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Learning curve (5-fold CV, dev split)", loc="left")
    ax.legend(fontsize=6.5)
    _save(fig, "learning_curve")


def lodo() -> None:
    d = _r("lodo.csv").sort_values("auc")
    j = _r("lodo.json")
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    y = np.arange(len(d))
    ax.scatter(d.auc, y, color=BLUE, s=22, zorder=3)
    ax.axvline(j["random_cv_auc_mean"], color=INK2, ls=":", lw=1)
    ax.text(j["random_cv_auc_mean"], len(d) - 0.5, " random-CV mean", fontsize=7, color=INK2)
    ax.set_yticks(y, [f"{r.district} (n={r.n_test})" for r in d.itertuples()])
    ax.set_xlabel("ROC-AUC on held-out district")
    ax.set_title("Leave-one-district-out", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, "lodo_auc")


def recourse_ablation() -> None:
    j = _r("ablation_recourse.json")
    ci = _r("confidence_intervals.json").get("recourse_ablation", {})
    v = pd.DataFrame(j["variants"])
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True)
    y = np.arange(len(v))[::-1]
    colors = [BLUE if n == "full" else GRAY for n in v.name]
    for ax, col, title, fmt in ((axes[0], "validity", "Validity (true project)", _pct),
                                (axes[1], "median_effort", "Median effort", lambda x: f"{x:.2f}"),
                                (axes[2], "robustness", "Robustness (12 alt. models)", _pct)):
        ax.barh(y, v[col], color=colors, height=0.6)
        lo = np.array([ci.get(n, {}).get(col, {}).get("ci_low", np.nan) for n in v.name])
        hi = np.array([ci.get(n, {}).get(col, {}).get("ci_high", np.nan) for n in v.name])
        ok = np.isfinite(lo)
        ax.errorbar(v[col][ok], y[ok], xerr=[v[col][ok] - lo[ok], hi[ok] - v[col][ok]], fmt="none", ecolor=INK,
                    capsize=2.5, elinewidth=1)
        for yy, val, h in zip(y, v[col], np.where(ok, hi, v[col])):
            ax.text(h + (0.02 if col != "median_effort" else 0.05), yy, fmt(val), va="center", fontsize=7, color=INK2)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        if col != "median_effort":
            ax.set_xlim(0, 1.18)
        else:
            ax.set_xlim(0, float(np.nanmax(np.where(ok, hi, v[col]))) * 1.25)
    axes[0].set_yticks(y, v.label)
    fig.suptitle("Recourse ablation: one component removed at a time (95% bootstrap CIs)", x=0.01, ha="left",
                 fontsize=9, fontweight="bold", color=INK)
    _save(fig, "ablation_recourse")


def effort_fairness() -> None:
    j = _r("effort_fairness.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, by in ((axes[0], "district"), (axes[1], "stage")):
        rows = sorted(j[by]["groups"], key=lambda r: r["median_effort"]["estimate"])
        y = np.arange(len(rows))
        for yy, r in zip(y, rows):
            m = r["median_effort"]
            c = BLUE if r["reliable"] else ORANGE
            ax.errorbar(m["estimate"], yy, xerr=[[m["estimate"] - m["ci_low"]], [m["ci_high"] - m["estimate"]]],
                        fmt="o" if r["reliable"] else "D", color=c, ms=5, capsize=2.5, elinewidth=1.2,
                        mfc=c if r["reliable"] else "white")
        ax.set_yticks(y, [f"{r[by]} (n={r['n']})" for r in rows])
        t = j[by]["tests"]["effort"]["all_groups"]
        sub = (f"Kruskal-Wallis H={t['H']:.1f}, p={t['p_value']:.3g}, eps²={t['epsilon_squared']:.3f}"
               if t["H"] is not None else t["note"])
        ax.set_title("By " + by + "\n" + sub, loc="left", fontsize=8.5)
        ax.set_xlabel("Median effort of minimal plan (95% CI)")
        ax.grid(axis="y", visible=False)
    axes[1].plot([], [], "D", color=ORANGE, mfc="white", label="n < 30 (unreliable)")
    axes[1].plot([], [], "o", color=BLUE, label="n ≥ 30")
    axes[1].legend(fontsize=7, loc="lower right")
    _save(fig, "effort_fairness")


def effort_robustness_frontier() -> None:
    j = _r("frontier.json")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    def err(d):
        return [[d["estimate"] - d["ci_low"]], [d["ci_high"] - d["estimate"]]]

    xs = [o["median_effort"]["estimate"] for o in j["ours"]]
    ys = [o["robustness"]["estimate"] for o in j["ours"]]
    ax.plot(xs, ys, color=BLUE, lw=1.6, zorder=3, label="Ours, margin 0 to 0.20")
    for o in j["ours"]:
        e, r = o["median_effort"], o["robustness"]
        ax.errorbar(e["estimate"], r["estimate"], xerr=err(e), yerr=err(r), fmt="o", ms=4.5, color=BLUE,
                    elinewidth=0.9, capsize=2, zorder=4)
        ax.annotate(f"{o['margin']:g}", (e["estimate"], r["estimate"]), xytext=(5, -9), textcoords="offset points",
                    fontsize=6.5, color=BLUE)
    for bl in j["baselines"]:
        e, r = bl["median_effort"], bl["robustness"]
        c = ORANGE if bl["method"] == j["reference"] else GRAY
        ax.errorbar(e["estimate"], r["estimate"], xerr=err(e), yerr=err(r), fmt="s", ms=4.5, color=c,
                    mfc="white", elinewidth=0.9, capsize=2, zorder=3)
        (dx, dy), ha = {"nun": ((5, -11), "left"), "shap_top2": ((-6, 5), "right")}.get(bl["method"], ((5, 4), "left"))
        ax.annotate(bl["label"], (e["estimate"], r["estimate"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.5, ha=ha, color=INK if c == ORANGE else INK2)
    allx = xs + [b["median_effort"]["estimate"] for b in j["baselines"]]
    if max(allx) / max(min(x for x in allx if x > 0), 1e-9) > 20:
        ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Median effort (MAD-scaled L1; log scale)" if ax.get_xscale() == "log"
                  else "Median effort (MAD-scaled L1)")
    ax.set_ylabel("Robustness (share of 12 alternative models)")
    ax.set_title(f"Effort vs robustness on {j['n_projects']:,} flagged test projects", loc="left")
    ax.plot([], [], "s", color=GRAY, mfc="white", label="Baselines")
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, "effort_robustness_frontier")


def make_all() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for fn in (auc_benchmark, calibration_curve, conformal_coverage, decision_curve, tier_delay_rate,
               advice_validity_effort, risk_vs_effort, robustness, stability, shap_summary, fixfirst_curve,
               fixfirst_capacity, learning_curve, lodo, recourse_ablation, effort_fairness,
               effort_robustness_frontier):
        fn()
