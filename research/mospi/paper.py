"""Numbers of the paper's official-data sections, each traced to its source file.

``python -m research.mospi.paper`` (PYTHONPATH=backend) writes

* ``results/mospi/paper_tables.json`` - every value with its ``<study>/<file>:<path>`` source,
* ``results/mospi/paper_tables.md``   - the same as Markdown (official data sources, prediction layer
  on the official reports, in-text facts),
* ``results/mospi/paper_tables.tex``  - the two tables in IEEE LaTeX.

The tables are keyed ``table_sources`` and ``table_results`` (paper v4-v9: Tables I and III; v2/v3:
Tables II and IX), so renumbering the paper does not change the keys. Facts carry a stable ``key``.

It reads only the MoSPI results folders (June 2024, October 2026, October 2026 not yet due, and the
June 2024 sensitivity study under the October 2026 label rule), the synthetic study's run manifest
(for its SHA-256) and the study metadata in ``common.STUDIES``, so
it runs in seconds after ``python -m research.mospi.run_all --study all``. Nothing here is typed
in by hand: if a study is rerun, rerun this and the paper tables follow. Derived values (cost in
lakh crore, number of project-list pages, lift over random, ...) name their formula.
``check_oct2026`` re-renders all three files and compares them byte for byte.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

import pandas as pd

from . import common
from .tables import _esc

log = logging.getLogger("research.mospi")
OUT_DIR = common.RESULTS
PAPER_VERSION = "v9"
TABLE_KEYS = ("table_sources", "table_results")
FULL = ("june2024", "oct2026")
UNIFIED = "june2024_unified"
RESULT_COLS = [("june2024", "June 2024"), ("oct2026", "Oct. 2026"), ("oct2026_nyd", "Oct. 2026, not yet due")]
SOURCE_COLS = [("june2024", "June 2024"), ("oct2026", "October 2026")]
MODEL_NAMES = {"majority": "Majority", "lr": "LR", "rf": "Random forest", "gb": "Gradient boosting",
               "hgb": "HistGB", "lgbm": "LightGBM", "xgb": "XGBoost", "dt": "Decision tree", "svc": "SVC (RBF)"}


# ------------------------------------------------------------------ source access
def _base(study: str):
    """``main`` is the synthetic-benchmark study in results/; the others are MoSPI studies."""
    return common.RESULTS.parent if study == "main" else common.STUDIES[study].results


def _read(study: str, f: str):
    p = _base(study) / f
    return pd.read_csv(p) if f.endswith(".csv") else json.loads(p.read_text(encoding="utf-8"))


def get(study: str, src: str) -> Any:
    """``file.json:a|0|b`` walks the JSON; ``file.csv:key=value:column`` reads one CSV cell
    (several filters: ``k1=v1;k2=v2``); ``file.csv:key=value:column:sum`` sums the column over
    all matching rows."""
    f, path = src.split(":", 1)
    obj = _read(study, f)
    if f.endswith(".csv"):
        parts = path.split(":")
        mask = pd.Series(True, index=obj.index)
        for flt in parts[0].split(";"):
            key, val = flt.split("=", 1)
            mask &= obj[key].astype(str) == val
        sel = obj.loc[mask, parts[1]]
        if len(parts) > 2 and parts[2] == "sum":
            return sel.sum().item()
        if len(sel) != 1:
            raise KeyError(f"{study}/{src}: {len(sel)} matching rows")
        return sel.iloc[0].item() if hasattr(sel.iloc[0], "item") else sel.iloc[0]
    for part in path.split("|"):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def _idx(study: str, f: str, list_key: str, match: Callable[[dict], bool]) -> int:
    return next(i for i, r in enumerate(_read(study, f)[list_key]) if match(r))


def _sel(study: str) -> int:
    cv = _read(study, "cv_sanction.json")
    return [r["model"] for r in cv["summary"]].index(cv["selected_model"])


def _top10(study: str) -> int:
    return _idx(study, "ranking.json", "rows", lambda r: r["kind"] == "fraction" and abs(r["value"] - 0.10) < 1e-9)


def _cell(study: str, *srcs: str, fn: Callable | None = None, formula: str | None = None,
          fmt: Callable[[Any], str] = str) -> dict:
    vals = [get(study, s) for s in srcs]
    v = fn(*vals) if fn else vals[0]
    out = {"value": v, "display": fmt(v), "sources": [f"{study}/{s}" for s in srcs]}
    if formula:
        out["formula"] = formula
    return out


def _meta(study: str, attr: str) -> dict:
    v = getattr(common.STUDIES[study], attr)
    return {"value": v, "display": v, "sources": [f"research/mospi/common.py:STUDIES[{study!r}].{attr}"]}


# ------------------------------------------------------------------ formatting
def f3(v) -> str:
    return f"{v:.3f}"


def int_(v) -> str:
    return f"{int(v):,}"


def pct1(v) -> str:
    return f"{100 * v:.1f}%"


def ci3(d) -> str:
    return f"[{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def pages(s: str) -> tuple[int, int]:
    a, b = re.search(r"PDF pages (\d+)-(\d+)", s).groups()
    return int(a), int(b)


# ------------------------------------------------------------------ Table II
def table_sources() -> list[dict]:
    J, O = "june2024", "oct2026"
    list_page = {J: "provenance.json:tables_used|table7", O: "provenance.json:tables_used|table6"}

    def row(label, cells):
        return {"label": label, "cells": cells}

    def page_cell(s):
        return _cell(s, "provenance.json:pdf_pages", list_page[s], fn=lambda n, t: f"{n} ({pages(t)[0]}–{pages(t)[1]})",
                     formula="total PDF pages (first–last page of the project list)")
    rows = [
        row("Edition", {s: _meta(s, "edition") for s in (J, O)}),
        row("Compiled from", {s: _meta(s, "compiled_from") for s in (J, O)}),
        row("Status as of", {s: _meta(s, "status_as_of") for s in (J, O)}),
        row("PDF pages (project list)", {s: page_cell(s) for s in (J, O)}),
        row("Ongoing projects", {s: _cell(s, "validation.json:rows", fmt=int_) for s in (J, O)}),
        row("Sectors", {s: _cell(s, "validation.json:n_sectors") for s in (J, O)}),
        row("States and UTs", {s: _cell(s, "dataset_profile.json:state_labels_listed|states_and_uts") for s in (J, O)}),
        row("Multi-state labels (projects)", {
            s: _cell(s, "dataset_profile.json:state_labels_listed|multi_state_labels",
                     "dataset_profile.json:state_labels_listed|multi_state_projects",
                     fn=lambda a, b: (a, b), formula="distinct multi-state labels (projects carrying one)",
                     fmt=lambda v: f"{v[0]} ({v[1]:,})") for s in (J, O)}),
        row("Implementing agencies", {s: _cell(s, "validation.json:n_agencies") for s in (J, O)}),
        row("North-East projects", {J: _cell(J, "validation.json:table6_overlap|codes_in_table6"),
                                    O: _cell(O, "validation.json:table5_projects")}),
        row("Original cost (Rs lakh crore)",
            {s: _cell(s, "validation.json:grand_total_vs_table1|original_cost|extracted", fn=lambda c: c / 1e5,
                      formula="extracted Rs crore / 1e5", fmt=lambda v: f"{v:.1f}") for s in (J, O)}),
        row("Completion months", {
            s: _cell(s, "validation.json:missing_values", formula="date fields printed in the project list",
                     fn=lambda mv: ", ".join(k.removesuffix("_completion") for k in
                                             ("original_completion", "revised_completion", "anticipated_completion")
                                             if k in mv)) for s in (J, O)}),
        row("Totals match the report", {
            J: _cell(J, "validation.json:sector_rows_all_match", "validation.json:state_rows_all_match",
                     fn=lambda a, b: "sectors, states" if a and b else "NO", formula="all sector and state rows match"),
            O: _cell(O, "validation.json:ministry_sector_all_match_table1", "validation.json:state_rows_all_match_table2",
                     fn=lambda a, b: "ministry–sector, states" if a and b else "NO",
                     formula="all ministry-sector cells and state rows match")}),
        row("PDF SHA-256 (first 12)", {s: _cell(s, "provenance.json:sha256", fn=lambda h: h[:12]) for s in (J, O)}),
    ]
    return rows


# ------------------------------------------------------------------ Table IX
def table_results() -> list[dict]:
    rows = []

    def row(label, cells):
        rows.append({"label": label, "cells": cells})
    studies = [s for s, _ in RESULT_COLS]
    row("Projects (delay rate)", {s: _cell(s, "dataset_profile.json:n_with_target", "dataset_profile.json:delay_rate",
                                           fn=lambda n, r: [n, r], fmt=lambda v: f"{v[0]:,} ({v[1]:.3f})")
                                  for s in studies})
    row("Selected model", {s: _cell(s, "cv_sanction.json:selected_model", fmt=lambda m: MODEL_NAMES.get(m, m))
                           for s in studies})
    row("CV ROC-AUC", {s: _cell(s, f"cv_sanction.json:summary|{_sel(s)}|auc_mean",
                                f"cv_sanction.json:summary|{_sel(s)}|auc_std",
                                fn=lambda m, sd: [m, sd], fmt=lambda v: f"{v[0]:.3f} ± {v[1]:.3f}") for s in studies})
    row("Test ROC-AUC", {s: _cell(s, "test_metrics.json:ci|auc|estimate", fmt=f3) for s in studies})
    row("   95% CI", {s: _cell(s, "test_metrics.json:ci|auc", fmt=ci3) for s in studies})
    row("Test Brier (majority)", {s: _cell(s, "test_metrics.json:ci|brier|estimate",
                                           "test_metrics.json:majority_baseline|brier",
                                           fn=lambda b, m: [b, m], fmt=lambda v: f"{v[0]:.3f} ({v[1]:.3f})")
                                  for s in studies})
    row("Test ECE", {s: _cell(s, "test_metrics.json:ci|ece|estimate", fmt=f3) for s in studies})
    row("Coverage, split / Mondrian", {s: _cell(s, "conformal.json:split|coverage|estimate",
                                                "conformal.json:mondrian|coverage|estimate",
                                                fn=lambda a, b: [a, b], fmt=lambda v: f"{v[0]:.3f} / {v[1]:.3f}")
                                       for s in studies})
    row("Leave-one-sector-out AUC", {s: _cell(s, "loso.json:weighted_mean_auc", fmt=f3) for s in studies})
    row("Top 10% captures (random)", {s: _cell(s, f"ranking.json:rows|{_top10(s)}|share_of_delayed_captured",
                                               f"ranking.json:rows|{_top10(s)}|random_expected_share",
                                               fn=lambda c, r: [c, r], fmt=lambda v: f"{v[0]:.3f} ({v[1]:.3f})")
                                      for s in studies})
    row("Deadline-passed rule, test AUC", {
        **{s: _cell(s, "snapshot_check.json:rule_auc_test|estimate", fmt=f3) for s in FULL},
        "oct2026_nyd": {"value": None, "display": "—", "sources": [],
                        "formula": "undefined: no project in this group is past its original month"}})
    row("Test projects", {s: _cell(s, "test_metrics.json:n_test", fmt=int_) for s in studies})
    # Not-yet-due test projects of each study: the model vs calendar-only elapsed-time baselines
    # (research/mospi/experiments.py:elapsed_baseline; same test projects and resamples as the snapshot check).
    e = "elapsed_baseline.json:results"
    row("Not-yet-due test projects (delayed)", {s: _cell(s, "elapsed_baseline.json:n_test",
                                                         "elapsed_baseline.json:n_delayed_test",
                                                         fn=lambda n, k: [n, k], fmt=lambda v: f"{v[0]} ({v[1]})")
                                                for s in studies})
    # Row labels stay unique after strip(): consumers (README block, app) look rows up by label.
    for key, label, short in (("model", "  Model, AUC", "model"),
                              ("elapsed_months", "  Months since approval, AUC", "months since approval"),
                              ("elapsed_share", "  Share of planned time elapsed, AUC", "share elapsed")):
        row(label, {s: _cell(s, f"{e}|{key}|auc|estimate", fmt=f3) for s in studies})
        row(f"     95% CI, {short}", {s: _cell(s, f"{e}|{key}|auc", fmt=ci3) for s in studies})
    for key, label, short in (("elapsed_months", "  Model − months since approval", "model − months"),
                              ("elapsed_share", "  Model − share elapsed", "model − share")):
        row(label, {s: _cell(s, f"{e}|{key}|model_minus_baseline_auc|estimate", fmt=lambda v: f"{v:+.3f}")
                    for s in studies})
        row(f"     95% CI, {short} (paired)", {s: _cell(s, f"{e}|{key}|model_minus_baseline_auc",
                                                         fmt=lambda d: f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
                                                for s in studies})
    row("  Top 10% captures: model / share elapsed",
        {s: _cell(s, f"{e}|model|top10_captured|estimate", f"{e}|elapsed_share|top10_captured|estimate",
                  fn=lambda a, b: [a, b], fmt=lambda v: f"{v[0]:.3f} / {v[1]:.3f}") for s in studies})
    return rows


# ------------------------------------------------------------------ in-text facts (paper v4: Sections III-A, V, VII, availability)
def _n_due(s: str) -> int:
    return _idx(s, "snapshot_check.json", "groups", lambda g: g["group"] == "due_by_report_date")


def _n_nyd(s: str) -> int:
    return _idx(s, "snapshot_check.json", "groups", lambda g: g["group"] == "not_yet_due")


def _ci_fmt(nd: int = 3, sign: bool = False) -> Callable[[dict], str]:
    f = f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}"
    return lambda d: f"{f.format(d['estimate'])} [{f.format(d['ci_low'])}, {f.format(d['ci_high'])}]"


def facts() -> list[dict]:
    J, O, N = "june2024", "oct2026", "oct2026_nyd"
    out = []

    def add(key, section, label, cell):
        out.append({"key": key, "section": section, "label": label, **cell})
    # III-A: extraction and counts
    for s, lp in ((J, "provenance.json:tables_used|table7"), (O, "provenance.json:tables_used|table6")):
        add(f"{s}_list_pages", "III-A", f"{s}: PDF pages of the project list extracted",
            _cell(s, lp, fn=lambda t: pages(t)[1] - pages(t)[0] + 1, formula="last - first + 1"))
    add("june2024_listed", "III-A", "june2024: projects listed", _cell(J, "validation.json:rows", fmt=int_))
    add("june2024_modelled", "III-A", "june2024: projects modelled (with an original completion month)",
        _cell(J, "dataset_profile.json:n_with_target", fmt=int_))
    add("june2024_no_original", "III-A", "june2024: projects with no original completion month",
        _cell(J, "validation.json:missing_values|original_completion"))
    add("oct2026_modelled", "III-A", "oct2026: projects modelled", _cell(O, "dataset_profile.json:n_with_target", fmt=int_))
    add("oct2026_no_approval", "III-A", "oct2026: projects with no approval date",
        _cell(O, "validation.json:missing_values|date_of_approval"))
    add("june2024_roads", "III-A", "june2024: Road Transport and Highways projects",
        _cell(J, "validation_sector.csv:sector=ROAD TRANSPORT AND HIGHWAYS:projects_extracted", fmt=int_))
    add("june2024_rail", "III-A", "june2024: Railways projects",
        _cell(J, "validation_sector.csv:sector=RAILWAYS:projects_extracted"))
    add("oct2026_roads", "III-A", "oct2026: Roads & Highways sector projects",
        _cell(O, "validation_sector_totals.csv:sector=Roads & Highways:n:sum", fmt=int_))
    add("oct2026_rail", "III-A", "oct2026: Railways sector projects (all ministries)",
        _cell(O, "validation_sector_totals.csv:sector=Railways:n:sum"))
    add("oct2026_rail_ministry", "III-A", "oct2026: Railways sector projects under the Ministry of Railways",
        _cell(O, "validation_ministry_sector.csv:ministry=Ministry of Railways;sector=Railways:n"))
    add("oct2026_cells", "III-A", "oct2026: ministry-sector cells checked", _cell(O, "validation.json:ministry_sector_cells"))
    add("oct2026_states", "III-A", "oct2026: states compared with Table 2 of the report",
        _cell(O, "validation.json:states_compared_with_table2"))
    add("oct2026_agencies_merged", "III-A", "oct2026: distinct agencies after merging bracket-style duplicates",
        _cell(O, "dataset_profile.json:n_agencies"))
    for s in FULL:
        add(f"{s}_cost_diff", "III-A", f"{s}: grand total of original cost, extracted minus report (Rs crore)",
            _cell(s, "validation.json:grand_total_vs_table1|original_cost|diff", fmt=lambda v: f"{v:.2f}"))
    add("third_party_rows", "III-A", "oct2026: rows in the third-party tabulation", _cell(O, "team_csv_comparison.json:rows", fmt=int_))
    add("third_party_missing", "III-A", "oct2026: report projects missing from the third-party tabulation",
        _cell(O, "team_csv_comparison.json:serials_in_report_missing_from_file", fn=len))
    add("third_party_agency_diff", "III-A", "oct2026: agency values that differ in the third-party tabulation",
        _cell(O, "team_csv_comparison.json:field_differences|agency|n_differ"))
    add("third_party_code_diff", "III-A", "oct2026: project codes that differ in the third-party tabulation",
        _cell(O, "team_csv_comparison.json:field_differences|project_code|n_differ"))
    # V-A / V-B: target, calendar diagnostic, paired comparison
    for s in FULL:
        add(f"{s}_due_n", "V-A", f"{s}: past-deadline projects", _cell(s, f"snapshot_check.json:groups|{_n_due(s)}|n", fmt=int_))
        add(f"{s}_due_rate", "V-B", f"{s}: delay rate of past-deadline projects",
            _cell(s, f"snapshot_check.json:groups|{_n_due(s)}|delay_rate", fmt=pct1))
    add("june2024_due_not_delayed", "V-A", "june2024: past-deadline projects labelled not delayed (anticipated = original)",
        _cell(O, "comparison_with_june2024.json:june2024_label_diagnostic|n_due_labelled_not_delayed"))
    for s in FULL:
        add(f"{s}_calibration", "V-B", f"{s}: calibration chosen", _cell(s, "calibration.json:chosen"))
        add(f"{s}_rule_auc", "V-B", f"{s}: deadline-only rule, test ROC-AUC [95% CI]",
            _cell(s, "snapshot_check.json:rule_auc_test", fmt=_ci_fmt()))
        add(f"{s}_model_minus_rule", "V-B", f"{s}: model minus rule, test ROC-AUC, paired bootstrap [95% CI]",
            _cell(s, "snapshot_check.json:model_vs_rule_paired|model_minus_rule_auc_test", fmt=_ci_fmt(sign=True)))
        add(f"{s}_top_shap", "V-B", f"{s}: two largest SHAP features",
            _cell(s, "shap.json:importance|0|feature", "shap.json:importance|1|feature",
                  fn=lambda a, b: [a, b], fmt=lambda v: ", ".join(v)))
        g = "snapshot_check.json:model_auc_test_by_group|due_by_report_date"
        add(f"{s}_due_test", "V-B", f"{s}: past-deadline projects in the test split (delayed), model test ROC-AUC",
            _cell(s, f"{g}|n", f"{g}|delayed", f"{g}|auc|estimate", fn=lambda n, k, a: [n, k, a],
                  fmt=lambda v: f"{v[0]} ({v[1]}), {v[2]:.3f}"))
    j_model = get(J, "snapshot_check.json:model")
    add("june2024_nyd_n", "V-B", "june2024, not yet due: projects", _cell(J, f"snapshot_check.json:groups|{_n_nyd(J)}|n"))
    add("june2024_nyd_model", "V-B", "june2024, not yet due: CV model",
        _cell(J, "snapshot_check.json:model", fmt=lambda m: MODEL_NAMES.get(m, m)))
    add("june2024_nyd_cv", "V-B", "june2024, not yet due: CV ROC-AUC",
        _cell(J, f"snapshot_check.json:cv_within_group|not_yet_due|{j_model}|auc_mean",
              f"snapshot_check.json:cv_within_group|not_yet_due|{j_model}|auc_std",
              fn=lambda m, sd: [m, sd], fmt=lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"))
    # V-B: conformal coverage and the finite-sample check under exchangeability
    add("june2024_split_coverage", "V-B", "june2024: split-conformal coverage [95% CI]",
        _cell(J, "conformal.json:split|coverage", fmt=_ci_fmt()))
    add("june2024_split_class_coverage", "V-B", "june2024: split-conformal coverage, delayed / not delayed",
        _cell(J, "conformal.json:split|point|coverage_delayed", "conformal.json:split|point|coverage_not_delayed",
              fn=lambda a, b: [a, b], fmt=lambda v: f"{v[0]:.3f} / {v[1]:.3f}"))
    for s in FULL:
        add(f"{s}_coverage_null", "V-B", f"{s}: split-conformal test coverage under exchangeability: "
            "expected; central 95% range; P(coverage <= observed)",
            _cell(s, "conformal_check.json:split|expected_coverage", "conformal_check.json:split|range95_low",
                  "conformal_check.json:split|range95_high", "conformal_check.json:split|p_at_most_observed",
                  fn=lambda e, lo, hi, p: [e, lo, hi, p],
                  formula="beta-binomial(n_test, r, n_cal + 1 - r), r = rank of the conformal quantile",
                  fmt=lambda v: f"{v[0]:.3f}; [{v[1]:.3f}, {v[2]:.3f}]; {v[3]:.3f}"))
    add("june2024_mondrian_null", "V-B", "june2024: Mondrian test coverage of delayed projects under exchangeability: "
        "observed; P(coverage <= observed)",
        _cell(J, "conformal_check.json:mondrian|classes|delayed|coverage",
              "conformal_check.json:mondrian|classes|delayed|p_at_most_observed",
              fn=lambda c, p: [c, p], fmt=lambda v: f"{v[0]:.3f}; {v[1]:.3f}"))
    # V-B: not yet due (October 2026)
    t = "test_metrics.json:at_threshold"
    add("nyd_test_delayed", "V-B", "oct2026, not yet due: test projects (delayed)",
        _cell(N, "test_metrics.json:n_test", f"{t}|tp", f"{t}|fn", fn=lambda n, tp, fn_: [n, tp + fn_],
              formula="delayed = tp + fn at the threshold", fmt=lambda v: f"{v[0]} ({v[1]})"))
    add("nyd_auc_se", "V-B", "oct2026, not yet due: test ROC-AUC, bootstrap standard error and 95% CI width",
        _cell(N, "test_metrics.json:ci|auc", fn=lambda d: [d["se"], d["ci_high"] - d["ci_low"]],
              formula="width = ci_high - ci_low", fmt=lambda v: f"{v[0]:.3f}, {v[1]:.3f}"))
    add("nyd_ece", "V-B", "oct2026, not yet due: test ECE", _cell(N, "test_metrics.json:ci|ece|estimate", fmt=f3))
    add("nyd_split_coverage", "V-B", "oct2026, not yet due: split-conformal coverage [95% CI]",
        _cell(N, "conformal.json:split|coverage", fmt=_ci_fmt()))
    add("nyd_loso", "V-B", "oct2026, not yet due: leave-one-sector-out ROC-AUC", _cell(N, "loso.json:weighted_mean_auc", fmt=f3))
    add("nyd_top10_n", "V-B", "oct2026, not yet due: projects in the top 10% of the test split",
        _cell(N, f"ranking.json:rows|{_top10(N)}|top_n"))
    add("nyd_top10", "V-B", "oct2026, not yet due: top 10% captures, 95% CI",
        _cell(N, f"ranking.json:rows|{_top10(N)}|captured_ci", fmt=lambda d: f"{pct1(d['estimate'])} "
              f"[{pct1(d['ci_low'])}, {pct1(d['ci_high'])}]"))
    add("nyd_top10_lift", "V-B", "oct2026, not yet due: top 10% lift over random",
        _cell(N, f"ranking.json:rows|{_top10(N)}|lift_vs_random", fmt=lambda v: f"{v:.2f}×"))
    add("nyd_threshold", "V-B", "oct2026, not yet due: cost-tuned threshold", _cell(N, "test_metrics.json:threshold", fmt=f3))
    add("nyd_flagged", "V-B", "oct2026, not yet due: test projects flagged (of them delayed), share flagged",
        _cell(N, f"{t}|tp", f"{t}|fp", f"{t}|flag_rate", fn=lambda tp, fp, r: [tp + fp, tp, r],
              fmt=lambda v: f"{v[0]} ({v[1]}), {pct1(v[2])}"))
    add("nyd_precision_recall_f1", "V-B", "oct2026, not yet due: precision, recall, F1 at the threshold",
        _cell(N, f"{t}|precision", f"{t}|recall", f"{t}|f1", fn=lambda a, b, c: [a, b, c],
              fmt=lambda v: f"{v[0]:.2f}, {pct1(v[1])}, {v[2]:.2f}"))
    # V-B: elapsed-time baselines (fitted parts come from the training split only)
    for s in (J, O, N):
        for b in ("elapsed_months", "elapsed_share"):
            r = f"elapsed_baseline.json:results|{b}"
            add(f"{s}_{b}_direction", "V-B", f"{s}: {b} baseline, sign fixed on the training split (training AUC)",
                _cell(s, f"{r}|sign", f"{r}|train_auc", fn=lambda sg, a: [sg, a],
                      fmt=lambda v: f"{'+' if v[0] > 0 else '-'}1 ({v[1]:.3f})"))
        add(f"{s}_elapsed_missing", "V-B", f"{s}: not-yet-due projects without an approval month (training, test)",
            _cell(s, "elapsed_baseline.json:results|elapsed_months|n_missing_train",
                  "elapsed_baseline.json:results|elapsed_months|n_missing_test", fn=lambda a, b: [a, b],
                  fmt=lambda v: f"{v[0]}, {v[1]}"))
        add(f"{s}_elapsed_top10", "V-B", f"{s}: not-yet-due test, top 10% (projects): captured by model, "
                                         "months since approval, share elapsed (ties shared)",
            _cell(s, "elapsed_baseline.json:top10_n", "elapsed_baseline.json:results|model|top10_captured",
                  "elapsed_baseline.json:results|elapsed_months|top10_captured",
                  "elapsed_baseline.json:results|elapsed_share|top10_captured",
                  fn=lambda k, a, b, c: [k, a, b, c],
                  fmt=lambda v: f"{v[0]}: " + ", ".join(f"{pct1(d['estimate'])} [{pct1(d['ci_low'])}, "
                                                        f"{pct1(d['ci_high'])}]" for d in v[1:])))
    # IV-A / V-A: candidate pool. The official-data pool has seven candidates; the synthetic benchmark's
    # decision tree and RBF SVC were added on the same CV folds to check that the selection does not change
    # (research/mospi/experiments.py:pool_check). Stage-only LR has no counterpart (no stage field).
    P = "cv_sanction_pool_check.json"
    for s in (J, O, N, UNIFIED):
        add(f"{s}_pool_check", "IV-A", f"{s}: selection with decision tree and SVC added (unchanged?); "
                                       "CV ROC-AUC of decision tree, SVC; corrected p vs selected (AUC)",
            _cell(s, f"{P}:selected_model_full_pool", f"{P}:selection_unchanged", f"{P}:cv_auc|dt|mean",
                  f"{P}:cv_auc|svc|mean", f"{P}:nadeau_bengio_selected_vs_extra_auc|dt|p_value",
                  f"{P}:nadeau_bengio_selected_vs_extra_auc|svc|p_value", fn=lambda *v: list(v),
                  fmt=lambda v: f"{MODEL_NAMES.get(v[0], v[0])} ({'unchanged' if v[1] else 'CHANGED'}); "
                                f"{v[2]:.3f}, {v[3]:.3f}; p = {v[4]:.3f}, {v[5]:.3f}"))
    # V-B: June 2024 under the October 2026 label rule (sensitivity analysis; June results unchanged)
    U = UNIFIED
    add("unified_delay_rate", "V-B", "june2024, October 2026 label rule: projects (delay rate); June-rule delay rate",
        _cell(U, "dataset_profile.json:n_with_target", "dataset_profile.json:delay_rate",
              "dataset_profile.json:june_rule_delay_rate", fn=lambda n, r, j: [n, r, j],
              fmt=lambda v: f"{v[0]:,} ({v[1]:.3f}); {v[2]:.3f}"))
    add("unified_changed", "V-B", "june2024, October 2026 label rule: labels changed (of them not yet due)",
        _cell(U, "dataset_profile.json:n_label_changed_vs_june_rule",
              "dataset_profile.json:n_label_changed_not_yet_due", fn=lambda a, b: [a, b],
              fmt=lambda v: f"{v[0]} ({v[1]})"))
    add("unified_due_rate", "V-B", "june2024, October 2026 label rule: delay rate of past-deadline projects",
        _cell(U, f"snapshot_check.json:groups|{_n_due(U)}|delay_rate", fmt=pct1))
    add("unified_model", "V-B", "june2024, October 2026 label rule: selected model, CV ROC-AUC",
        _cell(U, "cv_sanction.json:selected_model", f"cv_sanction.json:summary|{_sel(U)}|auc_mean",
              f"cv_sanction.json:summary|{_sel(U)}|auc_std", fn=lambda m, a, sd: [m, a, sd],
              fmt=lambda v: f"{MODEL_NAMES.get(v[0], v[0])}, {v[1]:.3f} ± {v[2]:.3f}"))
    add("unified_test_auc", "V-B", "june2024, October 2026 label rule: model test ROC-AUC [95% CI]",
        _cell(U, "test_metrics.json:ci|auc", fmt=_ci_fmt()))
    add("unified_rule_auc", "V-B", "june2024, October 2026 label rule: deadline-only rule, test ROC-AUC [95% CI]",
        _cell(U, "snapshot_check.json:rule_auc_test", fmt=_ci_fmt()))
    add("unified_model_minus_rule", "V-B",
        "june2024, October 2026 label rule: model minus rule, test ROC-AUC, paired bootstrap [95% CI]",
        _cell(U, "snapshot_check.json:model_vs_rule_paired|model_minus_rule_auc_test", fmt=_ci_fmt(sign=True)))
    add("unified_ece_coverage", "V-B", "june2024, October 2026 label rule: test ECE; split / Mondrian coverage",
        _cell(U, "test_metrics.json:ci|ece|estimate", "conformal.json:split|coverage|estimate",
              "conformal.json:mondrian|coverage|estimate", fn=lambda a, b, c: [a, b, c],
              fmt=lambda v: f"{v[0]:.3f}; {v[1]:.3f} / {v[2]:.3f}"))
    add("unified_test_n", "V-B", "june2024, October 2026 label rule: test projects",
        _cell(U, "test_metrics.json:n_test", fmt=int_))
    # III-A / V-B: cross-edition linkage (why the editions are evaluated independently)
    L = "comparison_with_june2024.json:cross_edition_linkage"
    add("linkage_codes", "V-B", "October 2026 codes equal to a June 2024 code; legacy codes printed",
        _cell(O, f"{L}|oct_codes_matching_june_ids", f"{L}|oct_legacy_codes_printed", fn=lambda a, b: [a, b],
              fmt=lambda v: f"{v[0]}; {v[1]}"))
    add("linkage_names", "V-B", "exact name matches among uniquely named projects (June 2024, October 2026 uniquely "
                                "named); of them same original cost, completion and approval month",
        _cell(O, f"{L}|exact_name_matches", f"{L}|june_uniquely_named", f"{L}|oct_uniquely_named",
              f"{L}|name_matches_same_cost_completion_and_approval", fn=lambda a, b, c, d: [a, b, c, d],
              fmt=lambda v: f"{v[0]} ({v[1]:,}, {v[2]:,}); {v[3]}"))
    # Data and code availability: the synthetic benchmark
    add("synthetic_sha256", "Availability", "synthetic benchmark: SHA-256 (first 12)",
        _cell("main", "run_manifest.json:data_sha256", fn=lambda h: h[:12]))
    return out


# ------------------------------------------------------------------ render
def build() -> dict:
    return {"generated_by": "research/mospi/paper.py",
            "note": ("Every value is read from results/mospi/{,oct2026/,oct2026_not_yet_due/,june2024_unified_label/} "
                     "(and results/run_manifest.json "
                     "for the synthetic benchmark's hash); labels are schedule status at the report date, not final "
                     "outcomes; risks are model-estimated."),
            "table_sources": {"title": "Official data sources", "paper": "Table I",
                              "columns": dict(SOURCE_COLS), "rows": table_sources()},
            "table_results": {"title": "Prediction layer on the official MoSPI reports", "paper": "Table III",
                              "columns": dict(RESULT_COLS), "rows": table_results()},
            "facts": facts()}


def _md_cell(s: str) -> str:
    return str(s).replace("|", "\\|")


def render_md(d: dict) -> str:
    L = ["# Official MoSPI reports: paper numbers and their sources", "",
         "Generated by `research/mospi/paper.py` (do not edit); checked by `python -m research.mospi.check_oct2026`. "
         "Full sources per cell are in `paper_tables.json`. " + d["note"], ""]
    for key in TABLE_KEYS:
        t = d[key]
        title = f"{t['paper']} (paper {PAPER_VERSION}). {t['title']}"
        cols = list(t["columns"])
        L += [f"## {title}", "", "| Quantity | " + " | ".join(t["columns"][c] for c in cols) + " |",
              "|---|" + "---|" * len(cols)]
        L += ["| " + _md_cell(r["label"].strip()) + " | " + " | ".join(_md_cell(r["cells"][c]["display"]) for c in cols)
              + " |" for r in t["rows"]]
        L.append("")
    L += ["## In-text numbers", "", "| Section | Quantity | Value | Source |", "|---|---|---|---|"]
    for f in d["facts"]:
        src = "; ".join(f["sources"]) + (f" ({f['formula']})" if f.get("formula") else "")
        L.append(f"| {f['section']} | {_md_cell(f['label'])} | {_md_cell(f['display'])} | `{_md_cell(src)}` |")
    return "\n".join(L) + "\n"


def _tex(s: str) -> str:
    return (_esc(s).replace("±", r"$\pm$").replace("–", "--").replace("—", "--").replace("×", r"$\times$")
            .replace("^12", r"$^{12}$"))


def render_tex(d: dict) -> str:
    out = ["% Generated by research/mospi/paper.py from results/mospi; do not edit.", ""]
    specs = (("table_sources", "Official data sources", "tab:official_sources",
              "MoSPI Flash Reports on central-sector infrastructure projects of Rs 150 crore and above. States and UTs "
              "exclude PAN-India and offshore labels; June 2024 prints one multi-state label, October 2026 one per "
              "combination of states. 1 lakh crore = 10^12 rupees. June 2024: 1,810 "
              "projects listed, of which 1,779 have an original completion month and form the modelling frame; "
              "October 2026: all 1,862 are modelled."),
             ("table_results", "Prediction layer on the official MoSPI reports", "tab:official_results",
              "Sanction-time features only; brackets are 95\\% bootstrap CIs; CV is mean $\\pm$ s.d. over 15 folds. "
              "Not yet due: original completion after October 2026. Rule: original completion month on or before "
              "the report month. Not-yet-due test rows: the projects of each test split whose original completion "
              "is after the report month, ranked by the column's model or by a calendar-only baseline (direction "
              "and missing-value fill from the training split); model $-$ baseline is a paired bootstrap."))
    for key, cap, label, note in specs:
        t = d[key]
        cols = list(t["columns"])
        out += [r"\begin{table}[t]", r"\centering", r"\footnotesize", rf"\caption{{{cap}}}", rf"\label{{{label}}}",
                rf"\begin{{tabular}}{{l{'r' * len(cols)}}}", r"\toprule",
                "Quantity & " + " & ".join(_tex(t["columns"][c]) for c in cols) + r" \\", r"\midrule"]
        out += [_tex(r["label"].strip()) + " & " + " & ".join(_tex(r["cells"][c]["display"]) for c in cols) + r" \\"
                for r in t["rows"]]
        out += [r"\bottomrule", r"\end{tabular}", rf"\par\smallskip\parbox{{\columnwidth}}{{\scriptsize {_tex(note) if key == 'table_sources' else note}}}",
                r"\end{table}", ""]
    return "\n".join(out)


def render_all() -> dict[str, str]:
    d = build()
    return {"paper_tables.json": json.dumps(d, indent=2, ensure_ascii=False) + "\n",
            "paper_tables.md": render_md(d), "paper_tables.tex": render_tex(d)}


def make() -> None:
    for name, text in render_all().items():
        (OUT_DIR / name).write_text(text, encoding="utf-8")
        log.info("wrote %s", common._rel(OUT_DIR / name))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    make()
