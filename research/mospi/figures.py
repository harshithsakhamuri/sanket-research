"""MoSPI study figures (PNG + PDF in figures/mospi/), drawn only from files in results/mospi/."""
from __future__ import annotations

import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bhoomiguard.models import MODEL_LABELS

from ..figures import AQUA, BLUE, GRAY, INK2, LIGHT_GRAY, ORANGE  # shared palette + rcParams
from . import dataset as D
from .common import figures_dir, results_dir

log = logging.getLogger("research.mospi")
FIGURE_NAMES = ["cv_benchmark", "reliability", "conformal_coverage", "loso_auc", "shap_summary",
                "shap_beeswarm", "risk_ranking", "snapshot_check", "cv_status_aware"]


def _r(name: str):
    p = results_dir() / name
    return json.loads(p.read_text(encoding="utf-8")) if name.endswith(".json") else pd.read_csv(p)


def _save(fig, name: str) -> None:
    figures_dir().mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figures_dir() / f"{name}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    log.info("figure mospi/%s", name)


def _bench(file: str, out: str, title_suffix: str) -> None:
    cv = _r(file)
    s = pd.DataFrame(cv["summary"]).sort_values("auc_mean")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, metric, title in ((axes[0], "auc", "ROC-AUC (higher is better)"),
                              (axes[1], "brier", "Brier score (lower is better)")):
        for i, r in enumerate(s.itertuples()):
            c = BLUE if r.model == cv["selected_model"] else GRAY
            ax.errorbar(getattr(r, f"{metric}_mean"), i, xerr=getattr(r, f"{metric}_std"), fmt="o", color=c,
                        ms=5, capsize=2.5, elinewidth=1.2)
        ax.set_title(title + title_suffix, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("mean ± s.d. over 5×3 CV folds")
    axes[0].set_yticks(range(len(s)), [MODEL_LABELS[m] for m in s.model])
    _save(fig, out)


def cv_benchmark() -> None:
    _bench("cv_sanction.json", "cv_benchmark", "")


def cv_status_aware() -> None:
    _bench("cv_status_aware.json", "cv_status_aware", " — status-aware")


def reliability() -> None:
    rel = _r("reliability_test.csv")
    chosen = _r("calibration.json")["chosen"]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=LIGHT_GRAY, lw=1, ls="--", label="perfect calibration")
    for key, col, lab in (("uncalibrated", GRAY, "uncalibrated"), (chosen, BLUE, f"{chosen} (chosen)")):
        d = rel[(rel.model == key) & (rel["count"] > 0)]
        ax.plot(d.mean_predicted, d.observed_rate, marker="o", ms=5, color=col, label=lab)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted delay probability (test, 10 bins)")
    ax.set_ylabel("observed delay rate")
    ax.set_title("Reliability on the test split", loc="left")
    ax.legend(loc="upper left", fontsize=7.5)
    _save(fig, "reliability")


def conformal_coverage() -> None:
    cf = _r("conformal.json")
    keys = [("coverage", "overall"), ("coverage_delayed", "delayed"), ("coverage_not_delayed", "not delayed")]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = np.arange(len(keys))
    for off, (kind, col, lab) in zip((-0.17, 0.17), (("split", BLUE, "split"), ("mondrian", ORANGE, "Mondrian"))):
        est = [cf[kind][k]["estimate"] for k, _ in keys]
        lo = [cf[kind][k]["estimate"] - cf[kind][k]["ci_low"] for k, _ in keys]
        hi = [cf[kind][k]["ci_high"] - cf[kind][k]["estimate"] for k, _ in keys]
        ax.errorbar(x + off, est, yerr=[lo, hi], fmt="o", color=col, ms=6, capsize=3, label=lab)
    ax.axhline(1 - cf["alpha"], color=INK2, lw=1, ls="--")
    ax.text(len(keys) - 0.5, 1 - cf["alpha"] + 0.005, f"target {1 - cf['alpha']:.0%}", ha="right", va="bottom",
            fontsize=7.5, color=INK2)
    ax.set_xticks(x, [lab for _, lab in keys])
    ax.set_ylabel("empirical coverage (test, 95% CI)")
    ax.set_title(f"Conformal coverage, α = {cf['alpha']}", loc="left")
    ax.legend(loc="lower left", fontsize=7.5)
    ax.grid(axis="x", visible=False)
    _save(fig, "conformal_coverage")


def loso_auc() -> None:
    d = _r("loso.csv").sort_values("n")
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    y = np.arange(len(d))
    ax.errorbar(d.auc, y, xerr=[d.auc - d.auc_ci_low, d.auc_ci_high - d.auc], fmt="o", color=BLUE, ms=5, capsize=2.5)
    ax.axvline(0.5, color=LIGHT_GRAY, lw=1, ls="--")
    ax.set_yticks(y, [f"{s.title()} (n={n})" for s, n in zip(d.sector, d.n)])
    ax.set_xlabel("ROC-AUC on held-out sector (95% bootstrap CI)")
    ax.set_title("Leave-one-sector-out", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, "loso_auc")


def shap_summary() -> None:
    d = _r("shap_importance.csv").sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    ax.barh(d.label, d.mean_abs_shap, color=BLUE, height=0.6)
    for v, i in zip(d.mean_abs_shap, range(len(d))):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_xlabel("mean |SHAP| on test (log-odds; categoricals summed over levels)")
    ax.set_title("Drivers of predicted delay (sanction-time features)", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, "shap_summary")


def shap_beeswarm() -> None:
    import shap
    vals = _r("shap_test_values_onehot.csv")
    feats = _r("shap_test_features_onehot.csv")
    names = [c.split("__", 1)[1] for c in vals.columns]
    shap.summary_plot(vals.to_numpy(), feats.to_numpy(), feature_names=names, max_display=15, show=False,
                      plot_size=(6.0, 4.4))
    fig = plt.gcf()
    plt.title("SHAP values per input column (test, top 15)", loc="left", fontsize=9)
    _save(fig, "shap_beeswarm")


def risk_ranking() -> None:
    c = _r("ranking_curve.csv")
    n = len(c)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    x = c.top_n / n
    ax.plot(x, c.share_captured_oracle, color=LIGHT_GRAY, lw=1.2, ls=":", label="oracle")
    ax.plot(x, c.share_captured_model, color=BLUE, label="model ranking")
    ax.plot(x, c.share_captured_random, color=GRAY, lw=1.2, ls="--", label="random")
    for r in _r("ranking.json")["rows"]:
        if r["kind"] == "fraction" and r["value"] in (0.1, 0.3):
            ax.plot(r["top_n"] / n, r["share_of_delayed_captured"], "o", color=BLUE, ms=6)
            ax.annotate(f"top {r['value']:.0%}: {r['share_of_delayed_captured']:.0%}", (r["top_n"] / n,
                        r["share_of_delayed_captured"]), xytext=(6, -10), textcoords="offset points", fontsize=7.5,
                        color=INK2)
    ax.set_xlabel("share of test projects reviewed (highest predicted risk first)")
    ax.set_ylabel("share of delayed projects captured")
    ax.set_title("Risk ranking vs random (test)", loc="left")
    ax.legend(loc="lower right", fontsize=7.5)
    _save(fig, "risk_ranking")


def snapshot_check() -> None:
    s = _r("snapshot_check.json")
    g = pd.DataFrame(s["groups"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    lab = {"due_by_report_date": f"original completion\n≤ {s['report_month']}",
           "not_yet_due": f"original completion\n> {s['report_month']}"}
    for i, r in enumerate(g.itertuples()):
        ax.bar(i, r.delay_rate, color=[ORANGE, AQUA][i], width=0.55)
        ax.errorbar(i, r.delay_rate, yerr=[[r.delay_rate - r.ci_low], [r.ci_high - r.delay_rate]], color=INK2,
                    capsize=3)
        ax.text(i, r.ci_high + 0.02, f"{r.delay_rate:.1%}\n(n={r.n})", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(g)), [lab[x] for x in g.group])
    ax.set_ylim(0, 1.15); ax.set_ylabel("delay rate (Wilson 95% CI)")
    ax.set_title("Delay rate by due status at report date", loc="left")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    sub = s["model_auc_test_by_group"]
    two_groups = len(g) == 2
    items = [("all test", _r("test_metrics.json")["ci"]["auc"], BLUE),
             ("due-date rule\nonly", s["rule_auc_test"] if two_groups else None, GRAY),
             ("model, due\nsubgroup", sub.get("due_by_report_date", {}).get("auc"), ORANGE),
             ("model, not-yet-due\nsubgroup", sub.get("not_yet_due", {}).get("auc"), AQUA)]
    items = [it for it in items if it[1] is not None]   # AUC undefined for one-class / empty groups
    for i, (nm, d, col) in enumerate(items):
        ax.errorbar(i, d["estimate"], yerr=[[d["estimate"] - d["ci_low"]], [d["ci_high"] - d["estimate"]]],
                    fmt="o", color=col, ms=6, capsize=3)
    ax.axhline(0.5, color=LIGHT_GRAY, lw=1, ls="--")
    ax.set_xticks(range(len(items)), [it[0] for it in items], fontsize=7)
    ax.set_ylabel("test ROC-AUC (95% CI)"); ax.set_ylim(0.4, 1.0)
    ax.set_title("Test AUC: full vs subgroups", loc="left")
    ax.grid(axis="x", visible=False)
    _save(fig, "snapshot_check")


def make_all() -> None:
    for n in FIGURE_NAMES:
        globals()[n]()
