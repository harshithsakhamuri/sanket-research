"""Summary of every reported metric with the file (and JSON path / CSV row) it came from.

``results/summary.md`` lists the headline metrics; ``results/summary.csv``
lists every scalar in every results JSON (per-fold arrays excluded) plus key CSV rows.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from .common import RESULTS

log = logging.getLogger(__name__)
SKIP_KEYS = {"per_fold", "random_draws", "reliability", "reliability_uncalibrated"}


def _flatten(obj, prefix: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in SKIP_KEYS:
                continue
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        if len(obj) <= 60:
            for i, v in enumerate(obj):
                yield from _flatten(v, f"{prefix}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix, obj


def _get(name: str, path: str):
    """Value at ``path`` in a results JSON. Separators: '|' if present (keys may contain dots), else '.'."""
    obj = json.loads((RESULTS / name).read_text())
    if "|" in path:
        for part in path.split("|"):
            obj = obj[int(part)] if isinstance(obj, list) else obj[part]
        return obj
    for part in path.replace("]", "").split("."):
        if "[" in part:
            key, idx = part.split("[")
            obj = obj[key][int(idx)] if key else obj[int(idx)]
        else:
            obj = obj[part]
    return obj


def _csv(name: str, query: dict, col: str):
    d = pd.read_csv(RESULTS / name)
    for k, v in query.items():
        d = d[d[k] == v]
    return float(d.iloc[0][col])


def headline() -> list[tuple[str, object, str]]:
    sel = _get("cv_benchmark.json", "selected_model")
    summ = pd.read_csv(RESULTS / "cv_benchmark_summary.csv")
    rows: list[tuple[str, object, str]] = [
        ("Dataset rows", _get("dataset_profile.json", "n_rows"), "dataset_profile.json:n_rows"),
        ("Dataset SHA-256", _get("dataset_profile.json", "data_sha256"), "dataset_profile.json:data_sha256"),
        ("Delay rate", _get("dataset_profile.json", "class_balance.delay_rate"), "dataset_profile.json:class_balance.delay_rate"),
        ("District homogeneity chi2 p", _get("dataset_profile.json", "district_test.p_value"), "dataset_profile.json:district_test.p_value"),
        ("District Cramer's V", _get("dataset_profile.json", "district_test.cramers_v"), "dataset_profile.json:district_test.cramers_v"),
        ("Stage homogeneity chi2 p", _get("dataset_profile.json", "stage_test.p_value"), "dataset_profile.json:stage_test.p_value"),
        ("Selected model (CV)", sel, "cv_benchmark.json:selected_model"),
    ]
    for m in ("auc", "pr_auc", "f1", "f2", "brier", "ece"):
        rows.append((f"CV {m} of selected (mean)", _csv("cv_benchmark_summary.csv", {"model": sel}, f"{m}_mean"),
                     f"cv_benchmark_summary.csv:model={sel},{m}_mean"))
        rows.append((f"CV {m} of selected (sd)", _csv("cv_benchmark_summary.csv", {"model": sel}, f"{m}_std"),
                     f"cv_benchmark_summary.csv:model={sel},{m}_std"))
    runner = summ.iloc[1]["model"]
    rows.append((f"NB test AUC p ({sel} vs {runner})",
                 _csv("cv_nadeau_bengio.csv", {"other": runner, "metric": "auc"}, "p_value"),
                 f"cv_nadeau_bengio.csv:other={runner},metric=auc"))
    for k in ("auc", "pr_auc", "brier", "ece"):
        rows.append((f"Test {k}", _get("production_model.json", f"test.{k}"), f"production_model.json:test.{k}"))
    rows += [
        ("Calibration method", _get("calibration.json", "chosen"), "calibration.json:chosen"),
        ("Default cost ratio", _get("decision.json", "default_cost_ratio"), "decision.json:default_cost_ratio"),
        ("Default threshold", _get("decision.json", "default_threshold.threshold"), "decision.json:default_threshold.threshold"),
        ("Test recall @ threshold", _get("decision.json", "test_at_default.recall"), "decision.json:test_at_default.recall"),
        ("Test precision @ threshold", _get("decision.json", "test_at_default.precision"), "decision.json:test_at_default.precision"),
        ("Conformal coverage (target 0.90)", _get("conformal.json", "main.coverage"), "conformal.json:main.coverage"),
        ("Conformal coverage delayed", _get("conformal.json", "main.coverage_delayed"), "conformal.json:main.coverage_delayed"),
        ("Conformal mean set size", _get("conformal.json", "main.mean_set_size"), "conformal.json:main.mean_set_size"),
        ("Share 'uncertain'", _get("conformal.json", "main.share_uncertain_both"), "conformal.json:main.share_uncertain_both"),
        ("Monotone LGBM violation rate", _get("monotone.json", "models.lgbm_mono.monotonicity.overall_rate"), "monotone.json:models.lgbm_mono.monotonicity.overall_rate"),
        ("Unconstrained LGBM violation rate", _get("monotone.json", "models.lgbm.monotonicity.overall_rate"), "monotone.json:models.lgbm.monotonicity.overall_rate"),
        ("Production model violation rate", _get("monotone.json", "production_model_monotonicity.overall_rate"), "monotone.json:production_model_monotonicity.overall_rate"),
        ("Flagged test projects", _get("advice_audit.json", "n_flagged_test_projects"), "advice_audit.json:n_flagged_test_projects"),
        ("Old rule-minimum advice clears threshold", _get("advice_audit.json", "old_rule_advice_clears_threshold.rule_minimum"), "advice_audit.json:old_rule_advice_clears_threshold.rule_minimum"),
        ("Old rule-full advice clears threshold", _get("advice_audit.json", "old_rule_advice_clears_threshold.rule_full"), "advice_audit.json:old_rule_advice_clears_threshold.rule_full"),
    ]
    for m in pd.read_csv(RESULTS / "advice_audit_summary.csv").method:
        for col in ("validity", "median_effort", "robustness", "plausible_rate", "immutable_violation_rate"):
            rows.append((f"Advice {m} {col}", _csv("advice_audit_summary.csv", {"method": m}, col),
                         f"advice_audit_summary.csv:method={m},{col}"))
    for col in ("top1_agreement_all", "advice_valid_share_found_only"):
        rows.append((f"Stability {col} (mean)", _get("stability.json", f"mean.{col}"), f"stability.json:mean.{col}"))
    rows += [
        ("LODO AUC mean", _get("lodo.json", "auc_mean"), "lodo.json:auc_mean"),
        ("LODO AUC min", _get("lodo.json", "auc_min"), "lodo.json:auc_min"),
        ("Random-CV minus LODO AUC", _get("lodo.json", "auc_gap_random_minus_lodo"), "lodo.json:auc_gap_random_minus_lodo"),
        ("Ablation drop_district dAUC", _csv("ablation_tests.csv", {"other": "drop_district", "metric": "auc"}, "mean_diff"),
         "ablation_tests.csv:other=drop_district,metric=auc"),
        ("Ablation drop_district p", _csv("ablation_tests.csv", {"other": "drop_district", "metric": "auc"}, "p_value"),
         "ablation_tests.csv:other=drop_district,metric=auc"),
    ]
    for n in pd.read_csv(RESULTS / "fixfirst_at_capacity.csv").capacity:
        for col in ("fix_first_averted", "fix_first_effort", "risk_only_averted", "risk_only_effort"):
            rows.append((f"Fix-first N={n} {col}", _csv("fixfirst_at_capacity.csv", {"capacity": n}, col),
                         f"fixfirst_at_capacity.csv:capacity={n},{col}"))
    return rows


def _ci_rows(label: str, d: dict, src: str) -> list[tuple[str, object, str]]:
    return [(f"{label}", d["estimate"], src + ".estimate"),
            (f"{label} 95% CI low", d["ci_low"], src + ".ci_low"),
            (f"{label} 95% CI high", d["ci_high"], src + ".ci_high")]


def extra_headline() -> list[tuple[str, object, str]]:
    """New experiments: recourse ablation, bootstrap CIs, runtime, effort fairness."""
    rows: list[tuple[str, object, str]] = []
    ab = json.loads((RESULTS / "ablation_recourse.json").read_text())
    for i, v in enumerate(ab["variants"]):
        for k in ("validity", "claimed_validity", "median_effort", "plausible_rate", "immutable_violation_rate",
                  "robustness", "raw_identity_violation_rate"):
            rows.append((f"Recourse ablation {v['name']} {k}", v[k], f"ablation_recourse.json:variants[{i}].{k}"))
    ci = json.loads((RESULTS / "confidence_intervals.json").read_text())
    f = "confidence_intervals.json:"
    for k in ("auc", "pr_auc", "brier", "ece"):
        rows += _ci_rows(f"Test {k} (production)", ci["test_split"]["production"][k], f + f"test_split.production.{k}")
    rows += _ci_rows("Conformal coverage (alpha 0.10)", ci["conformal"]["0.10"]["coverage"], f + "conformal.0.10.coverage")
    rows += _ci_rows("Conformal coverage delayed (alpha 0.10)", ci["conformal"]["0.10"]["coverage_delayed"],
                     f + "conformal.0.10.coverage_delayed")
    for m, d in ci["advice"]["methods"].items():
        rows += _ci_rows(f"Advice {m} validity", d["validity"], f + f"advice.methods.{m}.validity")
        rows += _ci_rows(f"Advice {m} median effort", d["median_effort"], f + f"advice.methods.{m}.median_effort")
    rows += _ci_rows("Risk-vs-effort Spearman rho", ci["risk_effort_spearman"], f + "risk_effort_spearman")
    for k, d in ci["fixfirst_gain_over_risk_only"].items():
        if isinstance(d, dict):
            rows += _ci_rows(f"Fix-first gain over risk-only ({k})", d, f + f"fixfirst_gain_over_risk_only.{k}")
    for k, d in ci["stability"].items():
        rows += _ci_rows(f"Stability {k}", d, f + f"stability.{k}")
    rt = json.loads((RESULTS / "runtime.json").read_text())
    rows += [("Runtime CPU", rt["machine"]["cpu"], "runtime.json:machine.cpu"),
             ("Runtime logical cores", rt["machine"]["logical_cores"], "runtime.json:machine.logical_cores"),
             ("Runtime Python", rt["machine"]["python"], "runtime.json:machine.python"),
             ("Runtime projects timed", rt["n_projects"], "runtime.json:n_projects")]
    for i, m in enumerate(rt["methods"]):
        for k in ("mean_seconds", "median_seconds"):
            rows.append((f"Runtime {m['method']} {k}", m[k], f"runtime.json:methods[{i}].{k}"))
    fa = json.loads((RESULTS / "effort_fairness.json").read_text())
    for by in ("district", "stage"):
        for scope in ("all_groups", "reliable_groups_only"):
            t = fa[by]["tests"]["effort"][scope]
            for k in ("H", "p_value", "epsilon_squared", "eta_squared_h"):
                rows.append((f"Fairness {by} effort Kruskal-Wallis {scope} {k}", t[k],
                             f"effort_fairness.json:{by}.tests.effort.{scope}.{k}"))
        rows.append((f"Fairness {by} unreliable groups (n<30)", ", ".join(fa[by]["unreliable_groups"]) or "none",
                     f"effort_fairness.json:{by}.unreliable_groups"))
        for i, g in enumerate(fa[by]["groups"]):
            for k in ("median_effort", "validity", "mean_actions"):
                rows += _ci_rows(f"Fairness {by}={g[by]} (n={g['n']}) {k}", g[k],
                                 f"effort_fairness.json:{by}.groups[{i}].{k}")
    return rows


def _c(d, nd=3):
    return f"{d['estimate']:.{nd}f} [95% CI {d['ci_low']:.{nd}f}, {d['ci_high']:.{nd}f}]"


def frontier_line() -> str:
    j = json.loads((RESULTS / "frontier.json").read_text())
    ref = j["reference"]
    b = {x["method"]: x for x in j["baselines"]}[ref]
    pts = "; ".join(f"margin {o['margin']:g}: effort {o['median_effort']['estimate']:.2f}, robustness "
                    f"{o['robustness']['estimate']:.1%}" for o in j["ours"])
    m = j["smallest_margin_matching_reference"]
    end = (f"The smallest margin that matches or exceeds DiCE's robustness ({_c(b['robustness'])}) is {m['margin']:g}: "
           f"robustness {_c(m['robustness'])} at median effort {_c(m['median_effort'], 2)}, vs DiCE's median effort "
           f"{_c(b['median_effort'], 2)}." if m else
           f"No margin up to {max(j['margins']):g} reaches DiCE's robustness ({_c(b['robustness'])}).")
    return (f"- **Effort-robustness frontier ({j['n_projects']} flagged test projects, same 12 alternative models):** "
            f"{pts}. " + end)


def mondrian_line() -> str:
    j = json.loads((RESULTS / "conformal_mondrian.json").read_text())
    d = j["by_alpha"][f"{j['main_alpha']:.2f}"]
    s, m = d["standard"], d["mondrian"]
    return (f"- **Class-conditional (Mondrian) conformal, target 90%:** coverage for delayed projects "
            f"{_c(m['coverage_delayed'])} and non-delayed {_c(m['coverage_not_delayed'])} (standard: "
            f"{s['coverage_delayed']['estimate']:.3f} / {s['coverage_not_delayed']['estimate']:.3f}); "
            f"{m['share_labelled_uncertain']['estimate']:.1%} labelled *uncertain* "
            f"(standard: {s['share_labelled_uncertain']['estimate']:.1%}).")


def readme_extra() -> list[str]:
    ab = {v["name"]: v for v in json.loads((RESULTS / "ablation_recourse.json").read_text())["variants"]}
    ci = json.loads((RESULTS / "confidence_intervals.json").read_text())
    rt = json.loads((RESULTS / "runtime.json").read_text())
    fa = json.loads((RESULTS / "effort_fairness.json").read_text())
    rtm = {m["method"]: m for m in rt["methods"]}

    def c(d, nd=3):
        return f"{d['estimate']:.{nd}f} [95% CI {d['ci_low']:.{nd}f}, {d['ci_high']:.{nd}f}]"

    full = ab["full"]
    parts = [f"{ab[k]['label']}: validity {ab[k]['validity']:.1%}, robustness {ab[k]['robustness']:.1%}, "
             f"median effort {ab[k]['median_effort']:.2f}" for k in ab if k != "full"]
    kd = fa["district"]["tests"]["effort"]["all_groups"]
    ks = fa["stage"]["tests"]["effort"]["all_groups"]
    return [
        f"- **Bootstrap 95% CIs (1,000 resamples):** test AUC {c(ci['test_split']['production']['auc'])}; conformal "
        f"coverage {c(ci['conformal']['0.10']['coverage'])}; our advice median effort "
        f"{c(ci['advice']['methods']['ours']['median_effort'], 2)}; risk-vs-effort Spearman "
        f"{c(ci['risk_effort_spearman'])}.",
        f"- **Recourse ablation (vs full method with margin 0.05: validity {full['validity']:.1%}, robustness "
        f"{full['robustness']:.1%}, median effort {full['median_effort']:.2f}):** " + "; ".join(parts) + ".",
        f"- **Runtime ({rt['machine']['cpu']}, Python {rt['machine']['python']}, {rt['n_projects']} projects):** "
        f"our recourse {rtm['ours']['median_seconds']:.3f} s median per project; DiCE "
        f"{rtm['dice']['median_seconds']:.3f} s; SHAP top-1 {rtm['shap_top1']['median_seconds']:.4f} s; "
        f"NUN {rtm['nun']['median_seconds']:.4f} s." if "dice" in rtm else "",
        frontier_line(),
        mondrian_line(),
        f"- **Effort fairness:** Kruskal-Wallis across districts H = {kd['H']:.2f}, p = {kd['p_value']:.3g}, "
        f"epsilon² = {kd['epsilon_squared']:.4f} ({kd['magnitude']}); across stages H = {ks['H']:.2f}, "
        f"p = {ks['p_value']:.3g}, epsilon² = {ks['epsilon_squared']:.4f} ({ks['magnitude']}). Unreliable groups "
        f"(n < 30): {', '.join(fa['stage']['unreliable_groups'] + fa['district']['unreliable_groups']) or 'none'}.",
    ]


def readme_block() -> str:
    """Markdown results + dataset-limitations text for README.md, built only from results/."""
    g = _get
    summ = pd.read_csv(RESULTS / "cv_benchmark_summary.csv")
    sel, run = summ.iloc[0], summ.iloc[1]
    nb = pd.read_csv(RESULTS / "cv_nadeau_bengio.csv")
    p_run = float(nb[(nb.other == run.model) & (nb.metric == "auc")].p_value.iloc[0])
    adv = pd.read_csv(RESULTS / "advice_audit_summary.csv").set_index("method")
    mar = pd.read_csv(RESULTS / "advice_margin_sensitivity.csv").set_index("margin")
    ff = pd.read_csv(RESULTS / "fixfirst_at_capacity.csv").set_index("capacity")
    fe = pd.read_csv(RESULTS / "fixfirst_effort_budget.csv").iloc[0]
    abl = pd.read_csv(RESULTS / "ablation_tests.csv")
    ad = abl[(abl.other == "drop_district") & (abl.metric == "auc")].iloc[0]
    prof = json.loads((RESULTS / "dataset_profile.json").read_text())
    stages = {r["current_stage"]: r["n"] for r in prof["per_stage"]}
    mono = json.loads((RESULTS / "monotone.json").read_text())
    msum = {r["model"]: r for r in mono["cv_summary"]}
    cost = json.loads((RESULTS / "advice_cost_sensitivity.json").read_text())
    dt = prof["district_test"]
    n10 = 10 if 10 in ff.index else ff.index[0]
    lines = [
        *official_block(),
        "#### Synthetic benchmark (all components; shows how the methods behave, not evidence about real projects)",
        "",
        f"- **Production model (chosen by CV):** {sel.label} - mean ROC-AUC {sel.auc_mean:.4f} ± {sel.auc_std:.4f} "
        f"over repeated stratified 5×3 CV. The runner-up ({run.label}, {run.auc_mean:.4f}) is not significantly "
        f"different (Nadeau-Bengio corrected t-test p = {p_run:.3f}); the choice among the top models is "
        "therefore not decisive.",
        f"- **Held-out test split:** ROC-AUC {g('production_model.json', 'test.auc'):.4f}, PR-AUC "
        f"{g('production_model.json', 'test.pr_auc'):.4f}, Brier {g('production_model.json', 'test.brier'):.4f}, "
        f"ECE {g('production_model.json', 'test.ece'):.4f}; calibration method `{g('calibration.json', 'chosen')}` "
        f"(chosen by nested-CV Brier; uncalibrated test Brier {g('calibration.json', 'test_metrics.uncalibrated.brier'):.4f}).",
        f"- **Decision layer:** cost ratio {g('decision.json', 'default_cost_ratio'):g}:1 gives threshold "
        f"{g('decision.json', 'default_threshold.threshold'):.3f} (tuned on validation), test recall "
        f"{g('decision.json', 'test_at_default.recall'):.3f}, precision {g('decision.json', 'test_at_default.precision'):.3f}.",
        f"- **Conformal (target 90%):** test coverage {g('conformal.json', 'main.coverage'):.3f} "
        f"(delayed projects only: {g('conformal.json', 'main.coverage_delayed'):.3f}); "
        f"{g('conformal.json', 'main.share_uncertain_both'):.1%} of test projects are labelled *uncertain*.",
        f"- **Advice audit ({g('advice_audit.json', 'n_flagged_test_projects')} flagged test projects, model-estimated):** "
        f"our recourse clears the threshold for {adv.loc['ours', 'validity']:.1%} at median effort "
        f"{adv.loc['ours', 'median_effort']:.2f}; the old rules clear it for {adv.loc['rule_minimum', 'validity']:.1%} "
        f"(minimum compliance, effort {adv.loc['rule_minimum', 'median_effort']:.2f}) and "
        f"{adv.loc['rule_full', 'validity']:.1%} (backlog cleared, effort {adv.loc['rule_full', 'median_effort']:.2f}).",
        f"- **Robustness trade-off:** minimal plans sit just under the threshold, so they stay valid under only "
        f"{mar.loc[0.0, 'bootstrap_validity']:.1%} of bootstrap retrains; a safety margin of 0.10 raises this to "
        f"{mar.loc[0.1, 'bootstrap_validity']:.1%} at median effort {mar.loc[0.1, 'median_effort']:.2f} "
        f"(vs {mar.loc[0.0, 'median_effort']:.2f}).",
        f"- **Effort weights matter:** {cost['uniform']['feature_usage']['acquired_land_parcels']:.1%} of minimal plans "
        "use parcel acquisition (MAD scaling makes parcels cheap); weighting parcels ×5 changes the action set "
        f"(mean Jaccard {cost['schemes']['parcels_x5']['mean_jaccard_vs_uniform']:.2f} vs uniform).",
        f"- **Fix-first:** under an effort budget of {fe.budget_share_of_total:.0%} of the total, fix-first averts "
        f"{fe.fix_first_averted:.1f} model-estimated delays vs {fe.risk_only_averted:.1f} for risk-only ranking. "
        f"Under a pure project-count capacity (N = {n10}) risk-only averts more ({ff.loc[n10, 'risk_only_averted']:.1f} "
        f"vs {ff.loc[n10, 'fix_first_averted']:.1f}) but uses {ff.loc[n10, 'risk_only_effort']:.1f} effort units vs "
        f"{ff.loc[n10, 'fix_first_effort']:.1f}.",
        f"- **Monotone constraints:** constrained LightGBM violates monotonicity on "
        f"{g('monotone.json', 'models.lgbm_mono.monotonicity.overall_rate'):.1%} of feasible moves vs "
        f"{g('monotone.json', 'models.lgbm.monotonicity.overall_rate'):.1%} unconstrained "
        f"(production model: {g('monotone.json', 'production_model_monotonicity.overall_rate'):.1%}); CV AUC "
        f"{msum['lgbm_mono']['auc_mean']:.4f} vs {msum['lgbm']['auc_mean']:.4f}.",
        f"- **Stability:** top-1 SHAP feature agrees across retrains for "
        f"{g('stability.json', 'mean.top1_agreement_all'):.1%} of test projects.",
        *[x for x in readme_extra() if x],
        "",
        "### Dataset limitations (from the analysis)",
        f"- **District carries almost no signal.** Delay rates differ slightly across the 20 districts "
        f"(chi-square p = {dt['p_value']:.3f}, Cramer's V = {dt['cramers_v']:.3f}, a negligible effect); removing "
        f"district changes CV AUC by {-ad.mean_diff:+.4f} (p = {ad.p_value:.2f}); leave-one-district-out AUC "
        f"{g('lodo.json', 'auc_mean'):.4f} matches random CV.",
        f"- **Rare stages.** Survey has {stages.get('Survey', 0)} projects and Notification "
        f"{stages.get('Notification', 0)} of {prof['n_rows']}; estimates for them are unreliable.",
        "- **Synthetic, unknown generating process** (`Data/PROVENANCE.md`): recourse, tiers and fix-first are "
        "tested only on this benchmark and have no real-data validation (the official reports contain no field an "
        "officer can change); binary label only (no delay duration, no monetary cost); advice effects are "
        "associational model estimates, not causal effects.",
    ]
    return "\n".join(lines)


def official_block() -> list[str]:
    """Headline numbers of the official MoSPI reports, read from results/mospi/paper_tables.json."""
    p = RESULTS / "mospi" / "paper_tables.json"
    if not p.is_file():
        return ["#### Official MoSPI reports: not run (`python -m research.mospi.run_all --study all`)", ""]
    d = json.loads(p.read_text(encoding="utf-8"))
    ix = {r["label"].strip(): r["cells"] for r in d["table_results"]["rows"]}
    facts = {f["key"]: f for f in d["facts"] if f.get("key")}

    def c(row, col):
        return ix[row][col]["display"]
    out = ["#### Official MoSPI reports (prediction layer; `results/mospi/paper_tables.md`)", ""]
    for col, name in (("june2024", "June 2024"), ("oct2026", "October 2026")):
        n_, rate = ix["Projects (delay rate)"][col]["value"]
        out.append(f"- **{name}:** {n_:,} projects, delay rate {rate:.3f}; {c('Selected model', col)} "
                   f"test ROC-AUC {c('Test ROC-AUC', col)} {c('95% CI', col)}, ECE {c('Test ECE', col)}, split/Mondrian "
                   f"coverage {c('Coverage, split / Mondrian', col)}. Deadline-only rule: {c('Deadline-passed rule, test AUC', col)}; "
                   f"paired model minus rule {facts[f'{col}_model_minus_rule']['display']}.")
    n = "oct2026_nyd"
    n_, rate = ix["Projects (delay rate)"][n]["value"]
    out += [f"- **October 2026, not yet due** (deadline rule undefined): {n_:,} projects, delay rate {rate:.3f}; "
            f"{c('Selected model', n)} test ROC-AUC {c('Test ROC-AUC', n)} {c('95% CI', n)} on "
            f"{c('Test projects', n)} test projects; top 10% by risk hold {facts['nyd_top10_lift']['display']} the "
            f"random share of rescheduled projects. But a calendar-only score, the share of the planned duration "
            f"already elapsed, reaches {c('Share of planned time elapsed, AUC', n)} on the same projects (paired model "
            f"minus baseline {c('Model − share elapsed', n)} {c('95% CI, model − share (paired)', n)}), so "
            f"forward-looking skill "
            f"beyond elapsed time is not shown.",
            f"- **Label rule:** June 2024 relabelled with the October 2026 rule gives test ROC-AUC "
            f"{facts['unified_test_auc']['display']} against {facts['unified_rule_auc']['display']} for the deadline-only "
            f"rule (paired {facts['unified_model_minus_rule']['display']}); the June 2024 results above are unchanged.",
            "- Labels are schedule status at the report date, not final outcomes; recourse is not applied (no "
            "actionable fields).", ""]
    return out


def update_readme() -> None:
    readme = RESULTS.parent / "README.md"
    if not readme.is_file():
        return
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if start not in text or end not in text:
        return
    pre, rest = text.split(start, 1)
    _, post = rest.split(end, 1)
    readme.write_text(pre + start + "\n" + readme_block() + "\n" + end + post, encoding="utf-8")
    log.info("updated README.md results block")


ADVICE_METHODS = ["ours", "ours_margin_0.05", "rule_minimum", "rule_full", "shap_top1", "shap_top2", "shap_top3",
                  "nun", "dice", "maximal"]
CIF = "confidence_intervals.json"


def headline_v2() -> list[dict]:
    """Headline numbers of this run: value, 95% CI (when defined) and exact sources."""
    rows: list[dict] = []
    ci = json.loads((RESULTS / CIF).read_text())

    def add(section, name, src, ci_path=None, ci_file=CIF):
        f, path = src.split(":", 1)
        val = _csv_query(f, path) if f.endswith(".csv") else _get(f, path)
        d = None
        if ci_path:
            d = ci if ci_file == CIF else json.loads((RESULTS / ci_file).read_text())
            for k in ci_path.split("|"):
                d = d[int(k)] if isinstance(d, list) else d[k]
        rows.append({"section": section, "metric": name, "value": val,
                     "ci_low": d["ci_low"] if d else None, "ci_high": d["ci_high"] if d else None,
                     "source": src, "ci_source": f"{ci_file}:{ci_path}" if ci_path else ""})

    S = "Setup"
    add(S, "Flagged test projects", "advice_audit.json:n_flagged_test_projects")
    add(S, "Test projects", "advice_audit.json:n_test")
    add(S, "Decision threshold", "decision.json:default_threshold.threshold")
    add(S, "Cost ratio (missed delay : false alarm)", "decision.json:default_cost_ratio")
    add(S, "Selected model (CV)", "cv_benchmark.json:selected_model")
    S = "Model (test split)"
    for k in ("auc", "pr_auc", "brier", "ece"):
        add(S, f"Test {k}", f"production_model.json:test.{k}", f"test_split|production|{k}")
    S = "Conformal (alpha 0.10)"
    add(S, "Coverage", "conformal.json:main.coverage", "conformal|0.10|coverage")
    add(S, "Coverage, delayed projects", "conformal.json:main.coverage_delayed", "conformal|0.10|coverage_delayed")
    add(S, "Mean set size", "conformal.json:main.mean_set_size", "conformal|0.10|mean_set_size")
    add(S, "Share labelled uncertain", "conformal.json:main.share_uncertain_both", "conformal|0.10|share_uncertain")
    S = "Class-conditional (Mondrian) conformal vs standard (alpha 0.10)"
    M = "conformal_mondrian.json"
    for meth in ("standard", "mondrian"):
        for k in ("coverage", "coverage_delayed", "coverage_not_delayed", "share_labelled_uncertain",
                  "share_uncertain_both", "share_empty", "mean_set_size"):
            add(S, f"{meth}: {k}", f"{M}:by_alpha|0.10|{meth}|{k}|estimate", f"by_alpha|0.10|{meth}|{k}", M)
    S = "Advice audit (flagged test projects)"
    for m in ADVICE_METHODS:
        for col, key in (("validity", "validity"), ("median_effort", "median_effort"), ("robustness", "robustness")):
            add(S, f"{m}: {col}", f"advice_audit_summary.csv:method={m},{col}", f"advice|methods|{m}|{key}")
    add(S, "Old rule advice clears threshold (rule-minimum)", "advice_audit.json:old_rule_advice_clears_threshold.rule_minimum",
        "advice|methods|rule_minimum|validity")
    add(S, "Old rule advice clears threshold (rule-full)", "advice_audit.json:old_rule_advice_clears_threshold.rule_full",
        "advice|methods|rule_full|validity")
    add(S, "Risk-vs-effort Spearman rho (ours)", f"{CIF}:risk_effort_spearman|estimate", "risk_effort_spearman")
    S = "Fix-first gain over risk-only (model-estimated delays averted)"
    for k, d in ci["fixfirst_gain_over_risk_only"].items():
        if isinstance(d, dict):
            add(S, k, f"{CIF}:fixfirst_gain_over_risk_only|{k}|estimate", f"fixfirst_gain_over_risk_only|{k}")
    S = "Effort-robustness frontier (12 alternative models)"
    F = "frontier.json"
    fr = json.loads((RESULTS / F).read_text())
    for i, o in enumerate(fr["ours"]):
        for k in ("median_effort", "robustness", f"robustness_minus_{fr['reference']}"):
            add(S, f"ours margin {o['margin']:g}: {k}", f"{F}:ours|{i}|{k}|estimate", f"ours|{i}|{k}", F)
    for i, b in enumerate(fr["baselines"]):
        for k in ("median_effort", "robustness"):
            add(S, f"{b['method']}: {k}", f"{F}:baselines|{i}|{k}|estimate", f"baselines|{i}|{k}", F)
    if fr["smallest_margin_matching_reference"]:
        add(S, f"Smallest margin with robustness >= {fr['reference']}",
            f"{F}:smallest_margin_matching_reference|margin")
    S = "Stability (10 bootstrap retrains)"
    for k in ("top1_agreement_all", "top1_agreement_flagged", "top_actionable_lever_agreement_flagged",
              "advice_valid_share_found_only"):
        add(S, k, f"stability.json:mean.{k}", f"stability|{k}")
    S = "Runtime per project (seconds)"
    rt = json.loads((RESULTS / "runtime.json").read_text())
    add(S, "CPU", "runtime.json:machine.cpu")
    add(S, "Python", "runtime.json:machine.python")
    add(S, "Projects timed (sample)", "runtime.json:n_projects")
    for i, m in enumerate(rt["methods"]):
        for k in ("mean_seconds", "median_seconds"):
            add(S, f"{m['method']}: {k}", f"runtime.json:methods[{i}].{k}", f"runtime|{m['method']}|{k}")
    S = "Effort fairness (ours)"
    fa = json.loads((RESULTS / "effort_fairness.json").read_text())
    for by in ("district", "stage"):
        for scope in ("all_groups", "reliable_groups_only"):
            for k in ("H", "p_value", "epsilon_squared", "eta_squared_h"):
                add(S, f"{by} effort Kruskal-Wallis ({scope}) {k}", f"effort_fairness.json:{by}.tests.effort.{scope}.{k}")
        add(S, f"{by} groups with n < 30", f"effort_fairness.json:{by}.unreliable_groups")
    S = "Recourse ablation (all flagged test projects)"
    from .ablation_columns import ensure
    ab = ensure()
    cols = ("validity", "median_effort", "plausible_rate", "immutable_violation_rate", "direction_violation_rate",
            "identity_violation_rate", "mean_features_changed", "robustness")
    with_ci = {"validity", "median_effort", "plausible_rate", "immutable_violation_rate", "robustness"}
    for i, v in enumerate(ab["variants"]):
        for c in cols:
            add(S, f"{v['name']}: {c}", f"ablation_recourse.json:variants[{i}].{c}",
                f"recourse_ablation|{v['name']}|{c}" if c in with_ci else None)
    if "sampled" in ab:
        S = (f"Recourse ablation, fixed random sample (n = {ab['sampled']['n_projects']}, seed {ab['sampled']['seed']}); "
             "variant (e) vs full on the same sample")
        for i, v in enumerate(ab["sampled"]["variants"]):
            for c in cols:
                add(S, f"{v['name']}: {c}", f"ablation_recourse.json:sampled.variants[{i}].{c}",
                    f"recourse_ablation_sampled|{v['name']}|{c}" if c in with_ci else None)
    return rows


def _csv_query(name: str, q: str):
    cond, col = q.rsplit(",", 1)
    k, v = cond.split("=", 1)
    d = pd.read_csv(RESULTS / name)
    return float(d[d[k].astype(str) == v].iloc[0][col])


def fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, list):
        return ", ".join(map(str, v)) or "none"
    return str(v)


def make() -> None:
    rows = headline_v2()
    man = json.loads((RESULTS / "run_manifest.json").read_text()) if (RESULTS / "run_manifest.json").is_file() else {}
    ab = json.loads((RESULTS / "ablation_recourse.json").read_text())
    lines = ["# Results summary", "",
             "Every number below comes from this run of `make research` (seed 42, dataset SHA-256 "
             f"`{_get('dataset_profile.json', 'data_sha256')}`). Value and 95% CI are read from the files named in the "
             "last two columns; CIs are percentile bootstrap intervals over 1,000 resamples of the evaluated projects.", ""]
    if "sampled" in ab:
        lines += [f"**Sampling note:** ablation variant (e) was run only on a fixed random sample of "
                  f"{ab['sampled']['n_projects']} flagged test projects (seed {ab['sampled']['seed']}) and is reported "
                  "only against the full method on that same sample.", ""]
    section = None
    for r in rows:
        if r["section"] != section:
            section = r["section"]
            lines += ["", f"## {section}", "", "| Metric | Value | 95% CI | Source | CI source |", "|---|---|---|---|---|"]
        ci_txt = f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]" if r["ci_low"] is not None else "—"
        esc = lambda s: s.replace("|", "\\|")  # noqa: E731 - CI paths use "|"; escape so the table keeps 5 cells
        lines.append(f"| {r['metric']} | {fmt(r['value'])} | {ci_txt} | `{esc(r['source'])}` | "
                     f"{'`' + esc(r['ci_source']) + '`' if r['ci_source'] else '—'} |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    flat = [{"section": r["section"], "metric": r["metric"], "value": r["value"], "ci_low": r["ci_low"],
             "ci_high": r["ci_high"], "source": r["source"], "ci_source": r["ci_source"]} for r in rows]
    for p in sorted(RESULTS.glob("*.json")):
        if p.name == "run_manifest.json":
            continue
        for path, val in _flatten(json.loads(p.read_text())):
            flat.append({"section": f"all:{p.stem}", "metric": path, "value": val, "source": f"{p.name}:{path}"})
    pd.DataFrame(flat).to_csv(RESULTS / "summary.csv", index=False)
    log.info("wrote results/summary.md (%d headline rows) and results/summary.csv", len(rows))
    update_readme()
