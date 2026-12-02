"""June 2024 vs October 2026: side-by-side numbers, read only from the MoSPI results folders
(including the June 2024 sensitivity study under the October 2026 label rule).

Outputs: results/mospi/oct2026/comparison_with_june2024.json and .md. Every cell names its
source as ``<study>/<file>:<path>``. Also a diagnostic of the June 2024 label (read from the
June CSV; the June results are not changed): projects past their original completion date at
30 June 2024 whose anticipated date equals the original are labelled "not delayed" there,
whereas the October 2026 rule labels a still-ongoing past-deadline project delayed.
"""
from __future__ import annotations

import json
import logging
import re

import pandas as pd

from . import common

log = logging.getLogger("research.mospi")
STUDY_COLS = [("june2024", "June 2024, all"), ("june2024:nyd", "June 2024, not yet due (CV only)"),
              ("june2024_unified", "June 2024, all, October 2026 label rule"),
              ("oct2026", "Oct 2026, all"), ("oct2026_nyd", "Oct 2026, not yet due")]


def _load(study: str, f: str):
    return json.loads((common.STUDIES[study].results / f).read_text(encoding="utf-8"))


def _get(study: str, src: str):
    f, path = src.split(":", 1)
    obj = _load(study, f)
    for part in path.split("|"):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def _cell(study: str, src: str | None):
    if src is None:
        return {"value": None, "source": None}
    try:
        v = _get(study, src)
    except (KeyError, IndexError, TypeError, FileNotFoundError):
        return {"value": None, "source": f"{study}/{src} (not available)"}
    return {"value": v, "source": f"{study}/{src}"}


def _sel_row(study: str, file: str, key: str):
    cv = _load(study, file)
    i = [r["model"] for r in cv["summary"]].index(cv["selected_model"])
    return f"{file}:summary|{i}|{key}"


def _rank_src(study: str, frac: float) -> str:
    rows = _load(study, "ranking.json")["rows"]
    i = [j for j, r in enumerate(rows) if r["kind"] == "fraction" and abs(r["value"] - frac) < 1e-9][0]
    return f"ranking.json:rows|{i}"


def table() -> list[dict]:
    rows = []

    def add(metric, srcs: dict):
        rows.append({"metric": metric, **{k: _cell(k.split(":")[0], srcs.get(k)) for k, _ in STUDY_COLS}})
    full = ("june2024", "june2024_unified", "oct2026", "oct2026_nyd")
    two_groups = ("june2024", "june2024_unified", "oct2026")
    add("Projects modelled", {**{s: "dataset_profile.json:n_with_target" for s in full},
                              "june2024:nyd": "snapshot_check.json:groups|1|n"})
    add("Delay rate", {**{s: "dataset_profile.json:delay_rate" for s in full},
                       "june2024:nyd": "snapshot_check.json:groups|1|delay_rate"})
    add("Selected model (CV AUC)", {s: "cv_sanction.json:selected_model" for s in full})
    add("CV AUC of selected, mean", {**{s: _sel_row(s, "cv_sanction.json", "auc_mean") for s in full},
                                     "june2024:nyd": "snapshot_check.json:cv_within_group|not_yet_due|"
                                                     + _load("june2024", "snapshot_check.json")["model"] + "|auc_mean"})
    add("CV AUC of selected, s.d.", {**{s: _sel_row(s, "cv_sanction.json", "auc_std") for s in full},
                                     "june2024:nyd": "snapshot_check.json:cv_within_group|not_yet_due|"
                                                     + _load("june2024", "snapshot_check.json")["model"] + "|auc_std"})
    add("Test AUC", {s: "test_metrics.json:ci|auc" for s in full})
    add("Test Brier", {s: "test_metrics.json:ci|brier" for s in full})
    add("Majority-baseline Brier", {s: "test_metrics.json:majority_baseline|brier_ci" for s in full})
    add("Test ECE", {s: "test_metrics.json:ci|ece" for s in full})
    add("Test F1 (cost-ratio threshold)", {s: "test_metrics.json:ci|f1" for s in full})
    add("Split conformal coverage (target 0.90)", {s: "conformal.json:split|coverage" for s in full})
    add("Mondrian conformal coverage (target 0.90)", {s: "conformal.json:mondrian|coverage" for s in full})
    add("Leave-one-sector-out weighted AUC", {s: "loso.json:weighted_mean_auc" for s in full})
    add("Top 10% captures (share of delayed)", {s: _rank_src(s, 0.10) + "|captured_ci" for s in full})
    add("Top 10% random expectation", {s: _rank_src(s, 0.10) + "|random_expected_share" for s in full})
    add("Rule 'original date passed', test AUC", {s: "snapshot_check.json:rule_auc_test" for s in two_groups})
    add("Model minus rule, test AUC (paired)", {s: "snapshot_check.json:model_vs_rule_paired|model_minus_rule_auc_test"
                                                for s in two_groups})
    add("Delay rate, original date passed", {s: "snapshot_check.json:groups|0|delay_rate" for s in two_groups})
    add("Not-yet-due test projects", {s: "elapsed_baseline.json:n_test" for s in full})
    add("Not-yet-due test: model AUC", {s: "elapsed_baseline.json:results|model|auc" for s in full})
    add("Not-yet-due test: months-since-approval AUC", {s: "elapsed_baseline.json:results|elapsed_months|auc"
                                                         for s in full})
    add("Not-yet-due test: elapsed-share AUC", {s: "elapsed_baseline.json:results|elapsed_share|auc" for s in full})
    add("Not-yet-due test: model minus elapsed-share AUC (paired)",
        {s: "elapsed_baseline.json:results|elapsed_share|model_minus_baseline_auc" for s in full})
    add("STATUS-AWARE test AUC (not sanction-time)", {s: "status_aware.json:test_uncalibrated|auc" for s in full})
    return rows


def june_label_diagnostic() -> dict:
    prev = common.current().name
    try:
        common.use("june2024")
        D = common.dataset()
        m = D.modelling_frame(D.load())
    finally:
        common.use(prev)
    due = m["due_by_report_date"].astype(bool)
    zero = due & (m["delayed"] == 0)
    passed = zero & (m["anticipated_completion"] < D.REPORT_MONTH)
    return {"report_month": D.REPORT_MONTH, "n_due": int(due.sum()),
            "n_due_labelled_not_delayed": int(zero.sum()),
            "of_which_anticipated_before_report_month": int(passed.sum()),
            "of_which_anticipated_equals_report_month": int((zero & (m["anticipated_completion"] == D.REPORT_MONTH)).sum()),
            "serials_due_labelled_not_delayed": m.loc[zero, "serial_no"].astype(int).tolist(),
            "note": ("Read from Data/mospi/mospi_projects_june2024.csv with the June 2024 target. These projects were "
                     "still ongoing after their original completion month but have anticipated == original, so the "
                     "June label is 0. Under the October 2026 rule (overrun measured to max(expected, report month)) "
                     "those with an anticipated month before the report month would be 1. June results are unchanged.")}


def _norm_name(s) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", str(s).upper()).strip()


def linkage_diagnostic() -> dict:
    """Can a project be followed from the June 2024 list to the October 2026 list?

    Codes first: the October 2026 list prints PAIMANA project codes and a legacy-code column. Then exact
    project names (upper-cased, punctuation collapsed), among names that are unique within each edition;
    a matched pair is checked for the same original cost (to 0.01 crore), original completion month and
    approval month. Read from the two extracted CSVs; no record is changed and nothing is linked.
    """
    j = pd.read_csv(common.STUDIES["june2024"].csv_path, dtype=str)
    o = pd.read_csv(common.STUDIES["oct2026"].csv_path, dtype=str)
    june_ids = set(j["project_id"].dropna().str.strip())
    j["key"], o["key"] = j["project_name"].map(_norm_name), o["project_name"].map(_norm_name)
    ju, ou = j[~j["key"].duplicated(keep=False)], o[~o["key"].duplicated(keep=False)]
    mm = ju.merge(ou, on="key", suffixes=("_june", "_oct"))
    cost = (pd.to_numeric(mm["original_cost_cr_june"]).round(2) == pd.to_numeric(mm["original_cost_cr_oct"]).round(2))
    orig = mm["original_completion_june"] == mm["original_completion_oct"]
    appr = mm["date_of_approval_june"] == mm["date_of_approval_oct"]
    return {"n_june": int(len(j)), "n_oct": int(len(o)),
            "oct_codes_matching_june_ids": int(o["project_code"].dropna().str.strip().isin(june_ids).sum()),
            "oct_legacy_codes_printed": int(o["legacy_ocms_code"].notna().sum()),
            "june_uniquely_named": int(len(ju)), "oct_uniquely_named": int(len(ou)),
            "exact_name_matches": int(len(mm)), "name_matches_same_original_cost": int(cost.sum()),
            "name_matches_same_original_completion": int(orig.sum()),
            "name_matches_same_approval_month": int(appr.sum()),
            "name_matches_same_cost_completion_and_approval": int((cost & orig & appr).sum()),
            "note": ("Project codes changed with the move to the PAIMANA portal (no October 2026 code equals a June "
                     "2024 code and no legacy code is printed). Exact names link only a small share of projects, and "
                     "many linked pairs disagree on original cost or dates, so no project-level follow-up is made.")}


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, dict) and "estimate" in v:
        if v.get("ci_low") is None:
            return f"{v['estimate']:.3f}"
        return f"{v['estimate']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def make() -> dict:
    rows = table()
    diag = june_label_diagnostic()
    link = linkage_diagnostic()
    out = {"columns": [c for c, _ in STUDY_COLS], "column_labels": dict(STUDY_COLS), "rows": rows,
           "june2024_label_diagnostic": diag, "cross_edition_linkage": link,
           "notes": ["June 2024: target = anticipated - original completion (results/mospi).",
                     "October 2026: target = max(expected, 2026-10) - original completion, expected = revised if "
                     "printed else original (results/mospi/oct2026).",
                     "June 2024, October 2026 label rule: target = max(anticipated, 2024-06) - original completion "
                     "(sensitivity analysis, results/mospi/june2024_unified_label; the June 2024 results are "
                     "unchanged).",
                     "Not-yet-due test rows: the not-yet-due projects of each study's test split, scored by its "
                     "model and by calendar-only elapsed-time baselines (elapsed_baseline.json).",
                     "'Not yet due' = original completion after the report month. For June 2024 only the 5x3 CV "
                     "inside that group exists (snapshot_check.json); for October 2026 the whole pipeline was run "
                     "on that group (results/mospi/oct2026_not_yet_due).",
                     "Both reports list ongoing projects only; labels are status at the report date, not final "
                     "outcomes. Risks are model-estimated."]}
    dest = common.STUDIES["oct2026"].results
    (dest / "comparison_with_june2024.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    L = ["# June 2024 vs October 2026 (MoSPI / PAIMANA Flash Reports)", "",
         "Generated by `research/mospi/compare.py` from the results folders; each cell's source is in "
         "`comparison_with_june2024.json`. Brackets: 95% bootstrap CI (test split).", "",
         "| Metric | " + " | ".join(lbl for _, lbl in STUDY_COLS) + " |", "|---|" + "---|" * len(STUDY_COLS)]
    for r in rows:
        L.append(f"| {r['metric']} | " + " | ".join(_fmt(r[c]["value"]).replace("|", "\\|") for c, _ in STUDY_COLS)
                 + " |")
    L += ["", "## June 2024 label diagnostic", "",
          f"- Projects past their original completion at {diag['report_month']}: {diag['n_due']}",
          f"- Of these labelled not delayed (anticipated = original): {diag['n_due_labelled_not_delayed']}",
          f"- ... with the anticipated month already before {diag['report_month']}: "
          f"{diag['of_which_anticipated_before_report_month']}",
          f"- ... with the anticipated month equal to {diag['report_month']}: "
          f"{diag['of_which_anticipated_equals_report_month']}", "", diag["note"], "",
          "## Cross-edition linkage", "",
          f"- October 2026 project codes equal to a June 2024 code: {link['oct_codes_matching_june_ids']} "
          f"(legacy codes printed: {link['oct_legacy_codes_printed']})",
          f"- Exact name matches among uniquely named projects ({link['june_uniquely_named']} June 2024, "
          f"{link['oct_uniquely_named']} October 2026): {link['exact_name_matches']}",
          f"- ... with the same original cost: {link['name_matches_same_original_cost']}; same original completion: "
          f"{link['name_matches_same_original_completion']}; same approval month: "
          f"{link['name_matches_same_approval_month']}; all three: "
          f"{link['name_matches_same_cost_completion_and_approval']}", "", link["note"], ""]
    L += [f"- {n}" for n in out["notes"]]
    (dest / "comparison_with_june2024.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote %s", common._rel(dest / "comparison_with_june2024.md"))
    return out
