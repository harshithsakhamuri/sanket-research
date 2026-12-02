"""<results dir>/summary.md for the October 2026 studies: every number with the file and path it came from.

Uses the June 2024 source syntax and resolver (``summary.get`` / ``value_ci``) on the active
study's results folder; ``check_oct2026`` re-reads every row.
"""
from __future__ import annotations

import logging

from . import common
from .common import load_json
from .summary import elapsed_rows, value_ci

log = logging.getLogger("research.mospi")


def rows() -> list[tuple[str, str, str]]:
    R: list[tuple[str, str, str]] = []
    st = common.current().name

    def add(section, metric, src):
        R.append((section, metric, src))
    if st == "oct2026":
        S = "Data (October 2026 report)"
        add(S, "PDF SHA-256", "provenance.json:sha256")
        add(S, "PDF pages", "provenance.json:pdf_pages")
        add(S, "Projects extracted (Table 6)", "validation.json:rows")
        add(S, "Serials contiguous", "validation.json:serials_contiguous")
        add(S, "Duplicate project codes", "validation.json:duplicate_project_codes")
        add(S, "Parse issues", "validation.json:parse_issue_count")
        add(S, "Ministry x sector cells all match Table 1", "validation.json:ministry_sector_all_match_table1")
        add(S, "Sector Total rows all match", "validation.json:sector_totals_all_match")
        add(S, "States all match Table 2", "validation.json:state_rows_all_match_table2")
        add(S, "Original cost diff vs Table 1 total (Rs cr)", "validation.json:grand_total_vs_table1|original_cost|diff")
        add(S, "Revised cost diff vs Table 1 total (Rs cr)", "validation.json:grand_total_vs_table1|revised_cost|diff")
        add(S, "Expenditure diff vs Table 1 total (Rs cr)",
            "validation.json:grand_total_vs_table1|cumulative_expenditure|diff")
        add(S, "Table 5 (North-East) projects", "validation.json:table5_projects")
        add(S, "Table 5 codes found in Table 6", "validation.json:table5_codes_in_table6")
        add(S, "Revised completion printed", "validation.json:date_checks|revised_completion_printed")
        add(S, "No revised completion", "validation.json:date_checks|no_revised_completion")
        add(S, "No revised date and original before 2026-10",
            "validation.json:date_checks|no_revised_and_original_before_report_month")
        add(S, "Revised date earlier than original", "validation.json:date_checks|revised_before_original")
        add(S, "Approval date after original completion",
            "validation.json:date_checks|approval_after_original_completion")
        add(S, "Missing approval date", "validation.json:missing_values|date_of_approval")
        if (common.results_dir() / "team_csv_comparison.json").is_file():
            add(S, "Third-party CSV rows", "team_csv_comparison.json:rows")
            add(S, "Third-party CSV: agency differs", "team_csv_comparison.json:field_differences|agency|n_differ")
    S = "Target"
    add(S, "Projects in modelling frame", "dataset_profile.json:n_with_target")
    add(S, "Delayed projects", "dataset_profile.json:n_delayed")
    add(S, "Delay rate (bootstrap CI)", "dataset_profile.json:delay_rate_bootstrap")
    add(S, "Overrun is a lower bound", "dataset_profile.json:n_overrun_lower_bound")
    if st == "june2024_unified":
        add(S, "Delay rate under the June 2024 rule", "dataset_profile.json:june_rule_delay_rate")
        add(S, "Labels changed vs the June 2024 rule", "dataset_profile.json:n_label_changed_vs_june_rule")
        add(S, "... of which not yet due", "dataset_profile.json:n_label_changed_not_yet_due")
    add(S, "Due by report date", "dataset_profile.json:n_due_by_report_date")
    add(S, "Median overrun, months (delayed)", "dataset_profile.json:overrun_months_delayed_only|median")

    cv = load_json("cv_sanction.json")
    S = "CV 5x3 (sanction-time)"
    add(S, "Selected model", "cv_sanction.json:selected_model")
    add(S, "Second model", "cv_sanction.json:second_model")
    for m in ("majority", "lr", "rf", "gb", "hgb", "lgbm", "xgb"):
        for k in ("auc_mean", "auc_std", "brier_mean"):
            add(S, f"{m} {k}", f"cv_sanction_summary.csv:model={m}:{k}")
    sel = cv["selected_model"]
    for k in ("pr_auc_mean", "f1_mean", "f2_mean", "ece_mean"):
        add(S, f"{sel} {k}", f"cv_sanction_summary.csv:model={sel}:{k}")
    for i, t in enumerate(cv["nadeau_bengio_top_two"]):
        add(S, f"NB {t['reference']} vs {t['other']} {t['metric']} p", f"cv_sanction.json:nadeau_bengio_top_two|{i}|p_value")

    S = "Held-out test"
    add(S, "Test n", "test_metrics.json:n_test")
    add(S, "Calibration chosen", "calibration.json:chosen")
    add(S, "Threshold (cost ratio 2)", "test_metrics.json:threshold")
    for k in ("auc", "pr_auc", "brier", "ece", "f1", "f2", "precision", "recall", "specificity", "expected_cost"):
        add(S, f"Test {k}", f"test_metrics.json:ci|{k}")
    add(S, "Majority baseline Brier", "test_metrics.json:majority_baseline|brier_ci")

    S = "Conformal (alpha 0.10)"
    for kind in ("split", "mondrian"):
        for k in ("coverage", "coverage_delayed", "coverage_not_delayed", "mean_set_size", "share_uncertain_both"):
            add(S, f"{kind} {k}", f"conformal.json:{kind}|{k}")

    S = "Snapshot check"
    s = load_json("snapshot_check.json")
    for i, g in enumerate(s["groups"]):
        add(S, f"Delay rate, {g['group']}", f"snapshot_check.json:groups|{i}|delay_rate")
        add(S, f"n, {g['group']}", f"snapshot_check.json:groups|{i}|n")
    if len(s["groups"]) == 2:
        add(S, "Rule 'due by report date' test AUC", "snapshot_check.json:rule_auc_test")
    for g, d in s["model_auc_test_by_group"].items():
        if d.get("auc") is not None:
            add(S, f"Model test AUC, {g}", f"snapshot_check.json:model_auc_test_by_group|{g}|auc")
        if s["model"] in s["cv_within_group"].get(g, {}):
            add(S, f"CV AUC within {g}", f"snapshot_check.json:cv_within_group|{g}|{s['model']}|auc_mean")

    elapsed_rows(add)

    S = "Leave-one-sector-out"
    lo = load_json("loso.json")
    add(S, "Sectors evaluated", "loso.json:n_sectors_evaluated")
    if lo["n_sectors_evaluated"]:
        add(S, "Weighted mean AUC", "loso.json:weighted_mean_auc")
    for i, r in enumerate(lo["per_sector"]):
        add(S, f"AUC {r['sector']}", f"loso.json:per_sector|{i}|auc_ci")

    S = "SHAP (mean |SHAP|, test)"
    for f in load_json("shap.json")["importance"]:
        add(S, f["feature"], f"shap_importance.csv:feature={f['feature']}:mean_abs_shap")

    S = "Risk ranking (test)"
    for i, r in enumerate(load_json("ranking.json")["rows"]):
        lab = f"top {r['value']:.0%}" if r["kind"] == "fraction" else f"top {r['value']}"
        add(S, f"Share of delayed captured, {lab}", f"ranking.json:rows|{i}|captured_ci")
        add(S, f"Random expectation, {lab}", f"ranking.json:rows|{i}|random_expected_share")

    S = "Regression check (overrun months, lower bound where the expected date has passed)"
    add(S, "Best model by CV MAE", "regression.json:best_by_cv_mae")
    for k in ("mae", "mae_mean_baseline", "r2", "spearman"):
        add(S, f"Test {k}", f"regression.json:test|{k}")

    S = "STATUS-AWARE variant (not sanction-time)"
    add(S, "Selected model", "status_aware.json:model")
    add(S, "CV AUC of selected", f"cv_status_aware_summary.csv:model={load_json('status_aware.json')['model']}:auc_mean")
    for k in ("auc", "pr_auc", "brier"):
        add(S, f"Test {k}", f"status_aware.json:test_uncalibrated|{k}")
    return R


_OCT_TARGET = ("Target: expected completion = revised completion if printed, else original; "
               "`time_overrun_months = max(expected, 2026-10) - original_completion`; `delayed = 1` if > 0. "
               "A project past its original deadline with no revised date is delayed, never on time. "
               "Label = status reported in October 2026. ")
_JUNE_UNIFIED_TARGET = ("Target (October 2026 rule applied to June 2024): expected completion = anticipated completion; "
                        "`time_overrun_months = max(expected, 2024-06) - original_completion`; `delayed = 1` if > 0. "
                        "A project past its original deadline is never on time. Label = status reported at "
                        "30 June 2024 (sensitivity analysis; the June 2024 results in results/mospi are unchanged). ")


def header() -> list[str]:
    st = common.current().name
    where = common._rel(common.results_dir())
    if st == "june2024_unified":
        title = ("# MoSPI Flash Report (June 2024) labelled with the October 2026 rule: real-data sensitivity "
                 "study, all modelled projects — every number and its source")
        target = _JUNE_UNIFIED_TARGET
    else:
        scope = ("all ongoing projects" if st == "oct2026" else
                 "only projects whose original completion month is after 2026-10 (not yet due)")
        title = f"# PAIMANA Flash Report (October 2026): real-data study, {scope} — every number and its source"
        target = _OCT_TARGET
    return [title, "",
            f"Generated by `research/mospi/summary_oct2026.py`; checked by `python -m research.mospi.check_oct2026`. "
            f"Paths are relative to `{where}/`. CIs are 95% percentile bootstrap (1,000 resamples, seed 42) "
            "except where the source is a CV summary (mean / s.d. over 5x3 folds).", "",
            target + "Features: agency, sector, state, log original cost, "
            "approval year, planned duration, is_north_east (sanction-time only).", "",
            "The recourse / advice method was not run on this data (no actionable fields).", ""]


def make() -> None:
    L = header()
    section = None
    esc = lambda s: s.replace("|", "\\|")  # noqa: E731  (CLAUDE.md: escape | inside cells)
    for sec, metric, src in rows():
        if sec != section:
            L += ["", f"## {sec}", "", "| Metric | Value | 95% CI | Source |", "|---|---|---|---|"]
            section = sec
        v, ci = value_ci(src)
        L.append(f"| {esc(metric)} | {v} | {ci} | `{esc(src)}` |")
    path = common.results_dir() / "summary.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote %s", common._rel(path))
