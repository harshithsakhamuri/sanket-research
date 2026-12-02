"""Consistency check for the October 2026 studies: ``python -m research.mospi.check_oct2026``.

For each of ``oct2026``, ``oct2026_nyd`` and the ``june2024_unified`` sensitivity study:
1. required results and every figure (PNG + PDF) exist and are non-empty;
2. every row of summary.md equals a fresh read of its source;
3. tables.tex is byte-identical to a fresh render.
Plus: results/mospi/paper_tables.{json,md,tex} (the paper's Tables II and IX and in-text
numbers) are byte-identical to a fresh render from the results folders; the PDF SHA-256 and CSV row count agree
with provenance/validation; the comparison file exists and each of its cells re-reads to the same value; in every
study the model's AUC in elapsed_baseline.json equals its not-yet-due AUC in snapshot_check.json (same test
projects and resamples); and (as in the June check) the synthetic benchmark's data files are not modified.
Exits non-zero on any failure.
"""
from __future__ import annotations

import json
import re
import sys

import pandas as pd

from bhoomiguard.data import sha256_file

from . import common, compare, paper, tables_oct2026
from .check import check_untouched
from .figures import FIGURE_NAMES
from .summary import value_ci

COMMON_REQUIRED = ["dataset_profile.json", "cv_sanction.json", "cv_status_aware.json", "calibration.json",
                   "test_metrics.json", "conformal.json", "conformal_check.json", "loso.json", "shap.json", "ranking.json", "regression.json",
                   "status_aware.json", "snapshot_check.json", "elapsed_baseline.json", "cv_sanction_pool_check.json",
                   "tables.tex", "summary.md",
                   "reliability_test.csv", "ranking_curve.csv", "test_predictions.csv"]
REQUIRED = {"oct2026": COMMON_REQUIRED + ["provenance.json", "validation.json", "validation_report.md",
                                          "validation_ministry_sector.csv", "validation_sector_totals.csv",
                                          "validation_state.csv", "validation_table5.csv", "spot_check_rows.csv",
                                          "comparison_with_june2024.json", "comparison_with_june2024.md"],
            "oct2026_nyd": COMMON_REQUIRED, "june2024_unified": COMMON_REQUIRED}
ELAPSED_STUDIES = ("june2024", "oct2026", "oct2026_nyd", "june2024_unified")


def check_files(study: str) -> list[str]:
    st = common.STUDIES[study]
    errs = [f"missing or empty: {common._rel(st.results / f)}" for f in REQUIRED[study]
            if not (st.results / f).is_file() or (st.results / f).stat().st_size == 0]
    for n in FIGURE_NAMES:
        for ext in ("png", "pdf"):
            p = st.figures / f"{n}.{ext}"
            if not p.is_file() or p.stat().st_size == 0:
                errs.append(f"missing or empty: {common._rel(p)}")
    return errs


def check_summary() -> tuple[int, list[str]]:
    errs, n = [], 0
    for line in (common.results_dir() / "summary.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith("| Metric |"):
            continue
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip()[1:-1])]
        if len(cells) != 4 or not cells[3].startswith("`"):
            errs.append(f"unparseable summary row: {line[:100]}")
            continue
        n += 1
        v, ci = value_ci(cells[3].strip("`"))
        if v != cells[1] or ci != cells[2]:
            errs.append(f"summary '{cells[0]}': {cells[1]} {cells[2]} != source {v} {ci}")
    return n, errs


def check_data() -> list[str]:
    st = common.STUDIES["oct2026"]
    errs = []
    prov = json.loads((st.results / "provenance.json").read_text(encoding="utf-8"))
    if sha256_file(st.pdf_path) != prov["sha256"]:
        errs.append("October 2026 PDF SHA-256 differs from provenance.json")
    val = json.loads((st.results / "validation.json").read_text(encoding="utf-8"))
    if len(pd.read_csv(st.csv_path)) != val["rows"]:
        errs.append("October 2026 CSV row count differs from validation.json")
    for k in ("ministry_sector_all_match_table1", "sector_totals_all_match", "state_rows_all_match_table2",
              "serials_contiguous"):
        if not val[k]:
            errs.append(f"validation.json: {k} is false")
    return errs


def check_comparison() -> tuple[int, list[str]]:
    st = common.STUDIES["oct2026"]
    saved = json.loads((st.results / "comparison_with_june2024.json").read_text(encoding="utf-8"))
    errs, n = [], 0
    for row in saved["rows"]:
        for col in saved["columns"]:
            c = row[col]
            if not c["source"] or c["source"].endswith("(not available)"):
                continue
            n += 1
            study, src = c["source"].split("/", 1)
            if compare._get(study, src) != c["value"]:
                errs.append(f"comparison '{row['metric']}' / {col}: stored value differs from {c['source']}")
    return n, errs


def check_elapsed() -> list[str]:
    """The elapsed-time comparison uses exactly the not-yet-due test projects of the snapshot check."""
    errs = []
    for study in ELAPSED_STUDIES:
        base = common.STUDIES[study].results
        e = json.loads((base / "elapsed_baseline.json").read_text(encoding="utf-8"))
        s = json.loads((base / "snapshot_check.json").read_text(encoding="utf-8"))
        g = s["model_auc_test_by_group"]["not_yet_due"]
        if (e["n_test"], e["n_delayed_test"]) != (g["n"], g["delayed"]):
            errs.append(f"{study}: elapsed_baseline.json test group differs from snapshot_check.json")
        elif g["auc"] is None or abs(e["results"]["model"]["auc"]["estimate"] - g["auc"]["estimate"]) > 1e-12:
            errs.append(f"{study}: model AUC in elapsed_baseline.json differs from snapshot_check.json")
    return errs


def check_pool() -> list[str]:
    """The pool check reuses the reported CV folds: the seven reported candidates keep their CV ROC-AUC,
    and the reported selection is the one the check starts from."""
    errs = []
    for study in ELAPSED_STUDIES:
        base = common.STUDIES[study].results
        pc = json.loads((base / "cv_sanction_pool_check.json").read_text(encoding="utf-8"))
        cv = json.loads((base / "cv_sanction.json").read_text(encoding="utf-8"))
        if pc["selected_model_reported"] != cv["selected_model"]:
            errs.append(f"{study}: pool check starts from a different selected model than cv_sanction.json")
        for r in cv["summary"]:
            if abs(pc["cv_auc"][r["model"]]["mean"] - r["auc_mean"]) > 1e-12:
                errs.append(f"{study}: pool check CV ROC-AUC of {r['model']} differs from cv_sanction.json")
    return errs


def check_paper() -> tuple[int, list[str]]:
    errs = []
    fresh = paper.render_all()
    for name, text in fresh.items():
        p = paper.OUT_DIR / name
        if not p.is_file():
            errs.append(f"missing: {common._rel(p)} (run python -m research.mospi.run_all --study paper)")
        elif p.read_text(encoding="utf-8") != text:
            errs.append(f"{common._rel(p)} differs from a fresh render (rerun --study paper)")
    d = json.loads(fresh["paper_tables.json"])
    n = sum(len(r["cells"]) for t in paper.TABLE_KEYS for r in d[t]["rows"]) + len(d["facts"])
    return n, errs


def main() -> int:
    errs: list[str] = []
    prev = common.current().name
    try:
        for study in ("oct2026", "oct2026_nyd", "june2024_unified"):
            common.use(study)
            errs += check_files(study)
            n, e = check_summary()
            errs += e
            text = (common.results_dir() / "tables.tex").read_text(encoding="utf-8")
            if tables_oct2026.render() != text:
                errs.append(f"{study}: tables.tex differs from a fresh render")
            print(f"{study}: {len(REQUIRED[study])} results files, {2 * len(FIGURE_NAMES)} figure files; "
                  f"summary rows checked: {n}; tables.tex compared")
        errs += check_data()
        errs += check_elapsed()
        print(f"elapsed-time baselines matched to the snapshot check: {len(ELAPSED_STUDIES)} studies")
        errs += check_pool()
        print(f"candidate-pool checks matched to the CV benchmark: {len(ELAPSED_STUDIES)} studies")
        n, e = check_comparison()
        errs += e
        print(f"comparison cells re-read from source: {n}")
        n, e = check_paper()
        errs += e
        print(f"paper tables: {n} cells re-rendered from source and compared")
        errs += check_untouched()
    finally:
        common.use(prev)
    for x in errs:
        print("FAIL:", x)
    print("ALL CHECKS PASSED" if not errs else f"{len(errs)} CHECK(S) FAILED")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
