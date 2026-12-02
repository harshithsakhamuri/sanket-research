"""results/mospi/summary.md: every reported MoSPI number with the file and path it came from.

Source syntax: ``file.json:key|key|0|key`` or ``file.csv:keycol=value:column``. When a JSON
source is a bootstrap record ({estimate, ci_low, ci_high}), the value is its estimate and
the CI column shows its 95% interval.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from .common import load_json, results_dir

log = logging.getLogger("research.mospi")


def get(src: str):
    f, path = src.split(":", 1)
    if f.endswith(".csv"):
        cond, col = path.split(":")
        k, v = cond.split("=", 1)
        d = pd.read_csv(results_dir() / f)
        row = d[d[k].astype(str) == v]
        if len(row) != 1:
            raise KeyError(src)
        x = row.iloc[0][col]
        return x.item() if hasattr(x, "item") else x
    obj = json.loads((results_dir() / f).read_text(encoding="utf-8"))
    for part in path.split("|"):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def fmt(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() and abs(v) >= 1 else f"{v:.4f}"
    return str(v).replace("|", "\\|")


def value_ci(src: str) -> tuple[str, str]:
    v = get(src)
    if isinstance(v, dict) and "estimate" in v:
        ci = "—" if v.get("ci_low") is None else f"[{v['ci_low']:.4f}, {v['ci_high']:.4f}]"
        return fmt(float(v["estimate"])), ci
    return fmt(v), "—"


def _idx(rows: list[dict], key: str, val) -> int:
    for i, r in enumerate(rows):
        if r[key] == val:
            return i
    raise KeyError(val)


def elapsed_rows(add) -> None:
    """Elapsed-time baselines on the not-yet-due test projects (shared with summary_oct2026)."""
    S = "Elapsed-time baselines (not-yet-due test projects)"
    add(S, "Test projects", "elapsed_baseline.json:n_test")
    add(S, "Delayed test projects", "elapsed_baseline.json:n_delayed_test")
    for k in ("model", "elapsed_months", "elapsed_share"):
        add(S, f"{k} AUC", f"elapsed_baseline.json:results|{k}|auc")
        add(S, f"{k} top 10% captured", f"elapsed_baseline.json:results|{k}|top10_captured")
        if k != "model":
            add(S, f"model minus {k} AUC (paired)", f"elapsed_baseline.json:results|{k}|model_minus_baseline_auc")
            add(S, f"{k} sign (training split)", f"elapsed_baseline.json:results|{k}|sign")


def rows() -> list[tuple[str, str, str]]:
    R: list[tuple[str, str, str]] = []

    def add(section, metric, src):
        R.append((section, metric, src))
    S = "Data"
    add(S, "PDF SHA-256", "provenance.json:sha256")
    add(S, "PDF pages", "provenance.json:pdf_pages")
    add(S, "Projects extracted (Table 7)", "validation.json:rows")
    add(S, "Duplicate project IDs", "validation.json:duplicate_project_ids")
    add(S, "Sector rows all match Table 1", "validation.json:sector_rows_all_match")
    add(S, "State rows all match Table 2", "validation.json:state_rows_all_match")
    add(S, "Original cost diff vs Table 1 total (Rs cr)", "validation.json:grand_total_vs_table1|original_cost|diff")
    add(S, "Anticipated cost diff vs Table 1 total (Rs cr)", "validation.json:grand_total_vs_table1|anticipated_cost|diff")
    add(S, "Table 6 codes", "validation.json:table6_overlap|codes_in_table6")
    add(S, "Table 6 codes found in Table 7", "validation.json:table6_overlap|table6_codes_found_in_table7")
    add(S, "Unique projects after de-dup (Tables 6+7)", "validation.json:table6_overlap|rows_after_dedup_by_project_id")
    add(S, "Parse issues logged (blank cells in PDF)", "validation.json:parse_issue_count")
    add(S, "Missing original completion", "validation.json:missing_values|original_completion")
    add(S, "Missing anticipated completion", "validation.json:missing_values|anticipated_completion")
    add(S, "Missing physical progress", "validation.json:missing_values|physical_progress_pct")
    add(S, "Projects with defined target", "dataset_profile.json:n_with_target")
    add(S, "Excluded (no target)", "dataset_profile.json:n_excluded_no_target")
    add(S, "Delayed projects", "dataset_profile.json:n_delayed")
    add(S, "Delay rate (bootstrap CI)", "dataset_profile.json:delay_rate_bootstrap")
    add(S, "Projects with negative overrun", "dataset_profile.json:n_overrun_negative")
    add(S, "Median overrun, months (all)", "dataset_profile.json:overrun_months|median")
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
    for k in ("sigmoid", "isotonic"):
        add(S, f"Training out-of-fold Brier {k} (selects the method)", f"calibration.json:train_oof|{k}|brier")
    for k in ("uncalibrated", "sigmoid", "isotonic"):
        add(S, f"Validation Brier {k}", f"calibration.json:validation|{k}|brier")
        add(S, f"Test Brier {k}", f"calibration.json:test_ci|{k}|brier")

    S = "Conformal (alpha 0.10)"
    for kind in ("split", "mondrian"):
        for k in ("coverage", "coverage_delayed", "coverage_not_delayed", "mean_set_size", "share_uncertain_both"):
            add(S, f"{kind} {k}", f"conformal.json:{kind}|{k}")

    S = "Snapshot check"
    s = load_json("snapshot_check.json")
    for i, g in enumerate(s["groups"]):
        add(S, f"Delay rate, {g['group']}", f"snapshot_check.json:groups|{i}|delay_rate")
        add(S, f"n, {g['group']}", f"snapshot_check.json:groups|{i}|n")
    add(S, "Rule 'due by report date' test AUC", "snapshot_check.json:rule_auc_test")
    for g in s["model_auc_test_by_group"]:
        add(S, f"Model test AUC, {g}", f"snapshot_check.json:model_auc_test_by_group|{g}|auc")
        add(S, f"CV AUC within {g}", f"snapshot_check.json:cv_within_group|{g}|{s['model']}|auc_mean")

    elapsed_rows(add)

    S = "Leave-one-sector-out"
    lo = load_json("loso.json")
    add(S, "Sectors evaluated", "loso.json:n_sectors_evaluated")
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
        add(S, f"Precision, {lab}", f"ranking.json:rows|{i}|precision_ci")

    S = "Regression check (overrun months)"
    add(S, "Best model by CV MAE", "regression.json:best_by_cv_mae")
    for k in ("mae", "mae_mean_baseline", "r2", "spearman"):
        add(S, f"Test {k}", f"regression.json:test|{k}")

    S = "STATUS-AWARE variant (not sanction-time)"
    add(S, "Selected model", "status_aware.json:model")
    add(S, "CV AUC of selected", f"cv_status_aware_summary.csv:model={load_json('status_aware.json')['model']}:auc_mean")
    for k in ("auc", "pr_auc", "brier"):
        add(S, f"Test {k}", f"status_aware.json:test_uncalibrated|{k}")
    return R


HEADER = ["# MoSPI Flash Report (June 2024): real-data study — every number and its source", "",
          "Generated by `research/mospi/summary.py`; checked by `python -m research.mospi.check`. "
          "Paths are relative to `results/mospi/`. CIs are 95% percentile bootstrap (1,000 resamples, seed 42) "
          "except where the source is a CV summary (mean / s.d. over 5x3 folds).", "",
          "Target: `time_overrun_months = anticipated_completion - original_completion` (months); "
          "`delayed = 1` if > 0. Label = status reported at 30 June 2024. Features: agency, sector, state, "
          "log original cost, approval year, planned duration, is_north_east (sanction-time only).", "",
          "The recourse / advice method was not run on this data (no actionable fields).", ""]


def make() -> None:
    L = list(HEADER)
    section = None
    for sec, metric, src in rows():
        if sec != section:
            L += ["", f"## {sec}", "", "| Metric | Value | 95% CI | Source |", "|---|---|---|---|"]
            section = sec
        v, ci = value_ci(src)
        esc = lambda s: s.replace("|", "\\|")  # noqa: E731  (CLAUDE.md: escape | inside cells)
        L.append(f"| {esc(metric)} | {v} | {ci} | `{esc(src)}` |")
    (results_dir() / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote results/mospi/summary.md")
