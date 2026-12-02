"""IEEE-style LaTeX tables generated from ``results/`` (written to results/tables.tex).

Every table carries 95% percentile-bootstrap confidence intervals (1,000
resamples of the evaluated projects, ``results/confidence_intervals.json``).
CV-based rows additionally show a test-split metric with its CI, because
fold summaries are not project resamples.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from bhoomiguard.models import MODEL_LABELS

from .common import RESULTS

log = logging.getLogger(__name__)
CI: dict = {}


def _r(name: str):
    p = RESULTS / name
    return json.loads(p.read_text()) if name.endswith(".json") else pd.read_csv(p)


def _g(*keys):
    """Safe nested lookup into the CI file."""
    d = CI
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _ci(d, nd: int = 3, pct: bool = False) -> str:
    if not d or d.get("ci_low") is None:
        return "--"
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.{nd}f}")
    return f"[{f(d['ci_low'])}, {f(d['ci_high'])}]"


def _esc(s) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _p(p) -> str:
    if p is None or pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _table(caption: str, label: str, header: list[str], rows: list[list[str]], align: str | None = None,
           note: str | None = None, wide: bool = False) -> str:
    env = "table*" if wide else "table"
    align = align or "l" + "c" * (len(header) - 1)
    lines = [rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\footnotesize", rf"\begin{{tabular}}{{{align}}}", r"\hline",
             " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\", r"\hline"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\hline", r"\end{tabular}"]
    if note:
        lines.append(rf"\\[2pt]\parbox{{\linewidth}}{{\scriptsize {note}}}")
    lines.append(rf"\end{{{env}}}")
    return "\n".join(lines)


CI_NOTE = "Brackets: 95\\% percentile-bootstrap CI over 1{,}000 resamples of the evaluated projects."


def benchmark() -> str:
    b = _r("cv_benchmark.json")
    rows = []
    for r in b["summary"]:
        name = MODEL_LABELS[r["model"]]
        if r["model"] == b["selected_model"]:
            name = rf"\textbf{{{name}}}"
        t = _g("benchmark_test", "models", r["model"], "auc")
        rows.append([name] + [f"{r[m + '_mean']:.3f}$\\pm${r[m + '_std']:.3f}"
                              for m in ("auc", "pr_auc", "f1", "f2", "brier", "ece")]
                    + [f"{t['estimate']:.3f} {_ci(t)}" if t else "--"])
    return _table("Repeated stratified 5$\\times$3 CV benchmark (mean$\\pm$s.d.) and test-split AUC with 95\\% CI. "
                  "Bold: model selected by mean CV ROC-AUC.", "tab:benchmark",
                  ["Model", "AUC", "PR-AUC", "F1", "F2", "Brier", "ECE", "Test AUC [95\\% CI]"], rows, wide=True,
                  note="F1/F2 use thresholds tuned on an inner validation split of each training fold. Test AUC: model "
                       "fitted once on the training split. " + CI_NOTE)


def nb_tests() -> str:
    d = _r("cv_nadeau_bengio.csv")
    d = d[d.metric.isin(["auc", "brier"])]
    rows = []
    for other, g in d.groupby("other", sort=False):
        a = g[g.metric == "auc"].iloc[0]
        br = g[g.metric == "brier"].iloc[0]
        t = _g("benchmark_test", "auc_diff_selected_minus_other", other)
        rows.append([MODEL_LABELS[other], f"{a.mean_diff:+.4f}", f"{a.t:.2f}", _p(a.p_value),
                     f"{br.mean_diff:+.4f}", _p(br.p_value), f"{t['estimate']:+.4f} {_ci(t, 4)}" if t else "--"])
    sel = MODEL_LABELS[d.reference.iloc[0]]
    return _table(f"Nadeau--Bengio corrected resampled $t$-tests: {_esc(sel)} minus each model (15 folds), and the paired "
                  "test-split AUC difference with 95\\% CI.", "tab:nbtests",
                  ["Model", r"$\Delta$AUC (CV)", "$t$", "$p$", r"$\Delta$Brier (CV)", "$p$", r"Test $\Delta$AUC [95\% CI]"],
                  rows, note=CI_NOTE)


def calibration() -> str:
    c = _r("calibration.json")
    rows = []
    for v in ("uncalibrated", "sigmoid", "isotonic"):
        cv = c["cv_metrics_training"][v]
        te = c["test_metrics"][v]
        name = v + (" (chosen)" if v == c["chosen"] else "")
        rows.append([name, f"{cv['brier']:.4f}", f"{cv['ece']:.4f}",
                     f"{te['brier']:.4f} {_ci(_g('test_split', 'calibration_variants', v, 'brier'), 4)}",
                     f"{te['ece']:.4f} {_ci(_g('test_split', 'calibration_variants', v, 'ece'), 4)}", f"{te['auc']:.4f}"])
    return _table("Calibration: nested-CV metrics on the training split (selection) and held-out test metrics.",
                  "tab:calibration", ["Variant", "CV Brier", "CV ECE", "Test Brier [95\\% CI]", "Test ECE [95\\% CI]",
                                      "Test AUC"], rows, wide=True, note=CI_NOTE)


def conformal() -> str:
    d = _r("conformal_alpha.csv")
    rows = []
    for r in d.itertuples():
        k = f"{r.alpha:.2f}"
        rows.append([f"{r.alpha:.2f}", f"{r.target_coverage:.2f}",
                     f"{r.coverage:.3f} {_ci(_g('conformal', k, 'coverage'))}",
                     f"{r.coverage_delayed:.3f} {_ci(_g('conformal', k, 'coverage_delayed'))}",
                     f"{r.coverage_not_delayed:.3f}", f"{r.mean_set_size:.3f}", f"{r.share_singleton:.3f}"])
    return _table("Split-conformal prediction on the test split (calibrated on validation).", "tab:conformal",
                  [r"$\alpha$", "Target", "Coverage [95\\% CI]", "Cov. delayed [95\\% CI]", "Cov. not delayed",
                   "Mean set size", "Singletons"], rows, wide=True, note=CI_NOTE)


def decision() -> str:
    d = _r("threshold_by_cost_ratio.csv")
    rows = []
    for r in d.itertuples():
        k = f"{r.cost_ratio:g}"
        rows.append([k, f"{r.threshold_tuned:.3f}", f"{r.threshold_bayes:.3f}",
                     f"{r.recall:.3f} {_ci(_g('decision', k, 'recall'))}",
                     f"{r.precision:.3f} {_ci(_g('decision', k, 'precision'))}", f"{r.flag_rate:.3f}",
                     f"{r.test_cost_tuned:.3f} {_ci(_g('decision', k, 'test_cost'))}", f"{r.test_cost_fixed_0_5:.3f}"])
    return _table("Cost-sensitive thresholds (tuned on validation) and test-split outcomes. Cost = mean cost per project "
                  "with false alarm = 1, missed delay = ratio.", "tab:decision",
                  ["Ratio", "$t$ tuned", "$t$ Bayes", "Recall [95\\% CI]", "Precision [95\\% CI]", "Flag rate",
                   "Cost (tuned) [95\\% CI]", "Cost ($t$=0.5)"], rows, wide=True, note=CI_NOTE)


def tiers() -> str:
    d = _r("tier_rates.csv")
    rows = [[r.tier, str(r.n), f"{r.mean_predicted:.3f}", f"{r.observed_delay_rate:.3f}", f"[{r.ci_low:.3f}, {r.ci_high:.3f}]"]
            for r in d.itertuples()]
    return _table("Validation-tuned risk tiers: observed delay rate on the test split.", "tab:tiers",
                  ["Tier", "$n$", "Mean predicted", "Observed rate", "95\\% CI (Wilson)"], rows)


def monotone() -> str:
    m = _r("monotone.json")
    rows = []
    s = {r["model"]: r for r in m["cv_summary"]}
    for k in ("lgbm", "lgbm_mono"):
        mm = m["models"][k]
        rows.append([MODEL_LABELS[k], f"{s[k]['auc_mean']:.4f}", f"{s[k]['brier_mean']:.4f}",
                     f"{mm['test']['auc']:.4f} {_ci(_g('monotone', k, 'auc'), 4)}",
                     f"{mm['monotonicity']['overall_rate']:.4f} {_ci(_g('monotone', k, 'violation_rate'), 4)}",
                     f"{mm['recourse_found_rate']:.3f}", f"{mm['median_effort_found']:.3f}", f"{mm['bootstrap_validity_found']:.3f}"])
    pm = m["production_model_monotonicity"]
    rows.append([f"Production ({_esc(MODEL_LABELS[pm['model']])})", "--", "--",
                 _ci(_g("monotone", "production", "auc"), 4),
                 f"{pm['overall_rate']:.4f} {_ci(_g('monotone', 'production', 'violation_rate'), 4)}", "--", "--", "--"])
    t = {(x["metric"]): x for x in m["nadeau_bengio_mono_vs_unconstrained"]}
    note = (f"Monotone minus unconstrained (Nadeau--Bengio): $\\Delta$AUC={t['auc']['mean_diff']:+.4f} "
            f"($p$={_p(t['auc']['p_value'])}), $\\Delta$Brier={t['brier']['mean_diff']:+.4f} ($p$={_p(t['brier']['p_value'])}). "
            + CI_NOTE)
    return _table("Monotone-constrained vs unconstrained LightGBM.", "tab:monotone",
                  ["Model", "CV AUC", "CV Brier", "Test AUC [95\\% CI]", "Viol. rate [95\\% CI]", "Recourse found",
                   "Median effort", "Boot. validity"], rows, wide=True, note=note)


def advice() -> str:
    s = _r("advice_audit_summary.csv")
    rows = []
    for r in s.itertuples():
        name = rf"\textbf{{{_esc(r.label)}}}" if r.method == "ours" else _esc(r.label)
        g = lambda k: _g("advice", "methods", r.method, k)  # noqa: E731
        rows.append([name, f"{r.validity:.3f} {_ci(g('validity'))}", f"{r.median_effort:.2f} {_ci(g('median_effort'), 2)}",
                     f"{r.mean_features_changed:.2f}", f"{r.plausible_rate:.3f}", f"{r.immutable_violation_rate:.3f}",
                     f"{r.direction_violation_rate:.3f}", f"{r.robustness:.3f} {_ci(g('robustness'))}"])
    n = _r("advice_audit.json")["n_flagged_test_projects"]
    return _table(f"Advice audit on all {n} flagged test projects (model-estimated).", "tab:advice",
                  ["Method", "Validity [95\\% CI]", "Med. effort [95\\% CI]", "Feat. changed", "Plausible", "Immut. viol.",
                   "Dir. viol.", "Robustness [95\\% CI]"], rows, wide=True,
                  note="Robustness: mean share of 12 alternative models (10 bootstrap retrains, LR, RF) under which the "
                       "advised project stays below the threshold. Plausible: 1-NN distance $\\le$ training q95. " + CI_NOTE)


def advice_tests() -> str:
    d = _r("advice_tests.csv")
    lab = {r.method: r.label for r in _r("advice_audit_summary.csv").itertuples()}
    rows = []
    for r in d.itertuples():
        e = _g("advice", "ours_minus_baseline", r.baseline, "median_effort_diff")
        rb = _g("advice", "ours_minus_baseline", r.baseline, "mean_robustness_diff")
        rows.append([_esc(lab[r.baseline]), f"{r.effort_median_diff:+.2f} {_ci(e, 2)}", _p(r.effort_p),
                     f"{r.effort_rank_biserial:+.2f}", f"{rb['estimate']:+.3f} {_ci(rb)}" if rb else "--",
                     _p(r.robustness_p), f"{r.robustness_rank_biserial:+.2f}",
                     f"{r.validity_ours_only}/{r.validity_baseline_only}", _p(r.validity_mcnemar_p)])
    return _table("Paired tests, ours minus baseline (Wilcoxon signed-rank with rank-biserial $r$; exact McNemar for validity).",
                  "tab:advicetests", ["Baseline", r"$\Delta$effort (median) [95\% CI]", "$p$", "$r$",
                                      r"$\Delta$robust. (mean) [95\% CI]", "$p$", "$r$", "Valid only ours/base", "$p$"],
                  rows, wide=True, note=CI_NOTE)


def margin() -> str:
    d = _r("advice_margin_sensitivity.csv")
    rows = []
    for r in d.itertuples():
        k = f"{r.margin:g}"
        rows.append([f"{r.margin:.3f}", f"{r.found_rate:.3f}",
                     f"{r.bootstrap_validity:.3f} {_ci(_g('margin', k, 'bootstrap_validity'))}",
                     f"{r.share_stable_badge:.3f} {_ci(_g('margin', k, 'share_stable_badge'))}",
                     f"{r.median_effort:.3f} {_ci(_g('margin', k, 'median_effort'))}", f"{r.mean_features_changed:.2f}"])
    return _table("Safety-margin sensitivity of our recourse (flagged test projects).", "tab:margin",
                  ["Margin", "Plan found", "Boot. validity [95\\% CI]", "Stable badge [95\\% CI]",
                   "Median effort [95\\% CI]", "Feat. changed"], rows, wide=True, note=CI_NOTE)


def cost_weights() -> str:
    c = _r("advice_cost_sensitivity.json")
    rows = [["uniform", f"{c['uniform']['validity']:.3f}", "1.000", "1.000", f"{c['uniform']['median_effort']:.3f}"]]
    for k, v in c["schemes"].items():
        rows.append([_esc(k), f"{v['validity']:.3f}",
                     f"{v['mean_jaccard_vs_uniform']:.3f} {_ci(_g('cost_weights', k, 'mean_jaccard'))}",
                     f"{v['share_identical_action_set']:.3f} {_ci(_g('cost_weights', k, 'share_identical'))}",
                     f"{v['median_effort_uniform_units']:.3f}"])
    r = c["random_weights_summary"]
    rows.append([f"random ({r['n_draws']} draws)", f"{r['validity_mean']:.3f}",
                 f"{r['mean_jaccard_mean']:.3f} {_ci(_g('cost_weights', 'random_mean', 'mean_jaccard'))}",
                 f"{r['share_identical_mean']:.3f}", "--"])
    return _table("Sensitivity of recommended action sets to the effort weights.", "tab:costweights",
                  ["Weights", "Validity", "Jaccard vs uniform [95\\% CI]", "Identical set [95\\% CI]",
                   "Median effort (uniform units)"], rows, wide=True, note=CI_NOTE)


def fixfirst() -> str:
    d = _r("fixfirst_at_capacity.csv")
    rows = [[str(r.capacity), f"{r.fix_first_averted:.2f}", f"{r.fix_first_effort:.1f}", f"{r.risk_only_averted:.2f}",
             f"{r.risk_only_effort:.1f}", f"{r.random_averted:.2f}",
             f"{r.fix_first_averted - r.risk_only_averted:+.2f} {_ci(_g('fixfirst_gain_over_risk_only', f'N={r.capacity}'), 2)}"]
            for r in d.itertuples()]
    e = _r("fixfirst_effort_budget.csv")
    rows2 = [[f"{100 * r.budget_share_of_total:.0f}\\%", f"{r.fix_first_averted:.2f} ({r.fix_first_n_projects})",
              f"{r.risk_only_averted:.2f} ({r.risk_only_n_projects})",
              f"{r.fix_first_averted - r.risk_only_averted:+.2f} "
              f"{_ci(_g('fixfirst_gain_over_risk_only', f'budget={round(r.budget_share_of_total, 4):g}'), 2)}"]
             for r in e.itertuples()]  # stored shares are 0.0199999...; CI keys use the nominal share
    t1 = _table("Fix-first vs risk-only under a project-count capacity $N$ (model-estimated delays averted, effort used).",
                "tab:fixfirst", ["$N$", "Fix-first averted", "Effort", "Risk-only averted", "Effort", "Random averted",
                                 "Gain [95\\% CI]"], rows, wide=True, note=CI_NOTE)
    t2 = _table("Fix-first vs risk-only under an effort budget (delays averted, projects acted on).", "tab:fixfirstbudget",
                ["Budget", "Fix-first", "Risk-only", "Gain [95\\% CI]"], rows2, note=CI_NOTE)
    return t1 + "\n\n" + t2


def stability() -> str:
    s = _r("stability.json")
    m, sd = s["mean"], s["std"]
    keys = [("top1_agreement_all", "Top-1 SHAP agreement (all test)"),
            ("top1_agreement_flagged", "Top-1 SHAP agreement (flagged)"),
            ("top_actionable_lever_agreement_flagged", "Top actionable lever agreement"),
            ("top3_jaccard_all", "Top-3 SHAP Jaccard"), ("advice_valid_share_found_only", "Advice still valid"),
            ("flag_agreement", "Flag decision agreement")]
    rows = [[lab, f"{m[k]:.3f}$\\pm${sd[k]:.3f}", _ci(_g("stability", k))] for k, lab in keys]
    return _table(f"Stability over {s['n_bootstrap']} bootstrap retrains (mean$\\pm$s.d. across retrains) with 95\\% CI "
                  "over projects.", "tab:stability", ["Quantity", "Value", "95\\% CI"], rows, align="lcc", note=CI_NOTE)


def generalisation() -> str:
    j = _r("lodo.json")
    a = _r("ablations.csv")
    t = {r.other: r for r in _r("ablation_tests.csv").itertuples() if r.metric == "auc"}
    rows = []
    for r in a.itertuples():
        ta = _g("feature_ablation_test", "models", r.ablation, "auc")
        td = _g("feature_ablation_test", "auc_diff_full_minus", r.ablation)
        rows.append([_esc(r.ablation), str(r.n_features), f"{r.auc_mean:.4f}$\\pm${r.auc_std:.4f}", f"{r.brier_mean:.4f}",
                     (f"{t[r.ablation].mean_diff:+.4f} ({_p(t[r.ablation].p_value)})" if r.ablation in t else "--"),
                     f"{ta['estimate']:.4f} {_ci(ta, 4)}" if ta else "--",
                     f"{td['estimate']:+.4f} {_ci(td, 4)}" if td else "--"])
    note = (f"Leave-one-district-out AUC: {j['auc_mean']:.4f}$\\pm${j['auc_std']:.4f} (range {j['auc_min']:.3f}--{j['auc_max']:.3f}) "
            f"vs random-CV {j['random_cv_auc_mean']:.4f}. " + CI_NOTE)
    return _table("Feature ablations (5$\\times$3 CV, production model type) with test-split AUC and paired difference.",
                  "tab:ablation", ["Variant", "Features", "CV AUC", "CV Brier", r"CV $\Delta$AUC ($p$)",
                                   "Test AUC [95\\% CI]", r"Test $\Delta$AUC [95\% CI]"], rows, wide=True, note=note)


def bottlenecks() -> str:
    d = _r("bottlenecks.csv")
    d = d[d.stage == "ALL"].sort_values("share_in_minimal_action_set", ascending=False)
    rows = [[_esc(r.factor), f"{r.share_in_minimal_action_set:.3f} {_ci(_g('bottlenecks', r.factor))}",
             f"{r.share_top_shap_lever:.3f}"] for r in d.itertuples()]
    return _table("Share of flagged test projects whose minimal action set needs each factor, and whose top positive "
                  "SHAP lever is that factor.", "tab:bottlenecks", ["Factor", "In minimal set [95\\% CI]", "Top SHAP lever"],
                  rows, note=CI_NOTE)


def _ablation_rows(variants: list[dict], ci_key: str) -> list[list[str]]:
    rows = []
    for v in variants:
        g = lambda k: _g(ci_key, v["name"], k)  # noqa: E731
        name = rf"\textbf{{{_esc(v['label'])}}}" if v["name"] == "full" else _esc(v["label"])
        rows.append([name, f"{v['validity']:.3f} {_ci(g('validity'))}", f"{v['median_effort']:.2f} {_ci(g('median_effort'), 2)}",
                     f"{v['plausible_rate']:.3f} {_ci(g('plausible_rate'))}",
                     f"{v['immutable_violation_rate']:.3f} {_ci(g('immutable_violation_rate'))}",
                     f"{v['direction_violation_rate']:.3f}", f"{v['identity_violation_rate']:.3f}",
                     f"{v['mean_features_changed']:.2f}", f"{v['robustness']:.3f} {_ci(g('robustness'))}",
                     f"{v['claimed_validity']:.3f}"])
    return rows


ABLATION_HEADER = ["Variant", "Validity [95\\% CI]", "Med. effort [95\\% CI]", "Plausible [95\\% CI]",
                   "Immut. viol. [95\\% CI]", "Dir. viol.", "Identity viol.", "Feat. changed", "Robustness [95\\% CI]",
                   "Claimed valid"]
ABLATION_NOTE = ("Validity is judged on the true project (derived fields recomputed); \"claimed valid\" is what the variant "
                 "itself believed. Identity viol.: pending parcels or land-pending \\% inconsistent with parcel counts in "
                 "the plan as produced. Dir. viol.: any actionable field moved in its infeasible direction. Immut. viol.: "
                 "district, stage, total parcels, total landowners or previous delay changed. ")


def recourse_ablation() -> str:
    from .ablation_columns import ensure
    j = ensure()
    sampled = j.get("sampled")
    note = ABLATION_NOTE + CI_NOTE
    caption = f"Recourse ablation on the {j['n_projects']} flagged test projects: one component removed at a time."
    if sampled:
        caption += (f" Variant (e) was run only on a fixed random sample of {sampled['n_projects']} flagged projects "
                    f"(seed {sampled['seed']}) and is reported in Table~\\ref{{tab:recourseablationsampled}} against the "
                    "full method on the same sample.")
    out = _table(caption, "tab:recourseablation", ABLATION_HEADER, _ablation_rows(j["variants"], "recourse_ablation"),
                 wide=True, note=note)
    if sampled:
        out += "\n\n" + _table(
            f"Recourse ablation, variant (e) vs the full method on the same fixed random sample of "
            f"{sampled['n_projects']} flagged test projects (seed {sampled['seed']}).", "tab:recourseablationsampled",
            ABLATION_HEADER, _ablation_rows(sampled["variants"], "recourse_ablation_sampled"), wide=True,
            note=ABLATION_NOTE + CI_NOTE)
    return out


def runtime() -> str:
    j = _r("runtime.json")
    lab = {r.method: r.label for r in _r("advice_audit_summary.csv").itertuples()}
    rows = []
    for m in j["methods"]:
        k = m["method"]
        rows.append([_esc(lab.get(k, k)), f"{m['mean_seconds']:.4f} {_ci(_g('runtime', k, 'mean_seconds'), 4)}",
                     f"{m['median_seconds']:.4f} {_ci(_g('runtime', k, 'median_seconds'), 4)}", f"{m['p95_seconds']:.4f}"])
    mc = j["machine"]
    setup = ", ".join(f"{_esc(k)} {v:.2f}\\,s" for k, v in j["setup_seconds"].items())
    return _table(f"Advice generation time per project (seconds; {j['n_projects']} flagged test projects, single process).",
                  "tab:runtime", ["Method", "Mean [95\\% CI]", "Median [95\\% CI]", "p95"], rows,
                  note=f"{_esc(mc['cpu'])}, {mc['logical_cores']} logical cores, Python {mc['python']}, "
                       f"{_esc(mc['platform'])}. One-off setup: {setup}. " + CI_NOTE)


def fairness() -> str:
    j = _r("effort_fairness.json")
    out = []
    for by in ("stage", "district"):
        rows = []
        for r in j[by]["groups"]:
            name = _esc(r[by]) + ("" if r["reliable"] else "$^{\\dagger}$")
            rows.append([name, str(r["n"]), f"{r['median_effort']['estimate']:.2f} {_ci(r['median_effort'], 2)}",
                         f"{r['validity']['estimate']:.3f} {_ci(r['validity'])}",
                         f"{r['mean_actions']['estimate']:.2f} {_ci(r['mean_actions'], 2)}"])
        te = j[by]["tests"]["effort"]
        tn = j[by]["tests"]["n_changed"]

        def kw(t):
            return (f"H={t['H']:.2f}, $p$={_p(t['p_value'])}, $\\varepsilon^2$={t['epsilon_squared']:.4f} ({t['magnitude']})"
                    if t["H"] is not None else _esc(t["note"]))
        note = (f"Kruskal--Wallis on effort, all groups: {kw(te['all_groups'])}; reliable groups only: "
                f"{kw(te['reliable_groups_only'])}. On number of actions, all groups: {kw(tn['all_groups'])}. "
                f"$^{{\\dagger}}$ fewer than {j['min_n_reliable']} projects (unreliable). " + CI_NOTE)
        out.append(_table(f"Effort fairness by {by} (flagged test projects, our recourse).", f"tab:fairness{by}",
                          [by.title(), "$n$", "Median effort [95\\% CI]", "Validity [95\\% CI]", "Mean actions [95\\% CI]"],
                          rows, wide=by == "district", note=note))
    return "\n\n".join(out)


def _est_ci(d, nd: int = 3) -> str:
    return f"{d['estimate']:.{nd}f} {_ci(d, nd)}"


def frontier() -> str:
    j = _r("frontier.json")
    ref = j["reference"]
    rows = []
    for o in j["ours"]:
        rows.append([f"Ours, margin {o['margin']:.3f}", _est_ci(o["median_effort"], 2), _est_ci(o["robustness"]),
                     _est_ci(o["validity"]), f"{o['found_rate']:.3f}", _est_ci(o[f"robustness_minus_{ref}"])])
    for b in j["baselines"]:
        name = rf"\textbf{{{_esc(b['label'])}}}" if b["method"] == ref else _esc(b["label"])
        rows.append([name, _est_ci(b["median_effort"], 2), _est_ci(b["robustness"]), _est_ci(b["validity"]),
                     f"{b['found_rate']:.3f}", "--"])
    m = j["smallest_margin_matching_reference"]
    note = (f"Robustness: mean share of the 12 alternative models of the advice audit (10 bootstrap retrains, LR, RF) "
            f"under which the advised project stays below the threshold. Effort: MAD-scaled L1. "
            + (f"Smallest margin whose robustness point estimate reaches DiCE's: {m['margin']:g} "
               f"(robustness {m['robustness']['estimate']:.3f} vs {m[f'{ref}_robustness']['estimate']:.3f}; median effort "
               f"{m['median_effort']['estimate']:.2f} vs {m[f'{ref}_median_effort']['estimate']:.2f}). "
               if m else "No margin up to 0.20 reaches DiCE's robustness point estimate. ") + CI_NOTE)
    return _table(f"Effort--robustness frontier of our recourse over the safety margin vs baselines "
                  f"({j['n_projects']} flagged test projects).", "tab:frontier",
                  ["Method", "Med. effort [95\\% CI]", "Robustness [95\\% CI]", "Validity [95\\% CI]", "Found",
                   r"$\Delta$robust. vs DiCE [95\% CI]"], rows, wide=True, note=note)


def conformal_mondrian() -> str:
    j = _r("conformal_mondrian.json")
    rows = []
    for k, d in j["by_alpha"].items():
        for meth, lab in (("standard", "Standard"), ("mondrian", "Mondrian")):
            x = d[meth]
            rows.append([k if meth == "standard" else "", lab, _est_ci(x["coverage"]), _est_ci(x["coverage_delayed"]),
                         _est_ci(x["coverage_not_delayed"]), _est_ci(x["share_labelled_uncertain"]),
                         f"{x['share_empty']['estimate']:.3f}", f"{x['mean_set_size']['estimate']:.3f}"])
    return _table("Standard vs class-conditional (Mondrian) split conformal on the test split (both calibrated on "
                  "validation).", "tab:conformalmondrian",
                  [r"$\alpha$", "Method", "Coverage [95\\% CI]", "Cov. delayed [95\\% CI]", "Cov. not delayed [95\\% CI]",
                   "Uncertain [95\\% CI]", "Empty", "Mean set size"], rows, align="llcccccc", wide=True,
                  note="Uncertain: both labels in the set, or the empty set (as labelled in the app). Mondrian uses one "
                       f"quantile per true label ({j['n_calibration_delayed']} delayed / "
                       f"{j['n_calibration_not_delayed']} non-delayed validation projects). " + CI_NOTE)


def render() -> str:
    """Full tables.tex text built from the current results files."""
    global CI
    p = RESULTS / "confidence_intervals.json"
    CI = json.loads(p.read_text()) if p.is_file() else {}
    parts = [r"% Auto-generated by research/tables.py from results/*. Do not edit by hand.",
             r"% Requires no extra packages (uses \hline); wide tables use table*."]
    for fn in (benchmark, nb_tests, calibration, conformal, decision, tiers, monotone, advice, advice_tests, margin,
               cost_weights, fixfirst, stability, generalisation, bottlenecks, recourse_ablation, runtime, fairness,
               frontier, conformal_mondrian):
        parts.append(fn())
    return "\n\n".join(parts) + "\n"


def make_all() -> None:
    (RESULTS / "tables.tex").write_text(render(), encoding="utf-8")
    log.info("wrote results/tables.tex")
