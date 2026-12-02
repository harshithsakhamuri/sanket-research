"""Step 1-2: provenance, extraction of Table 7 to CSV, and validation against Tables 1, 2, 6.

Outputs: results/mospi/provenance.json, Data/mospi/mospi_projects_june2024.csv,
results/mospi/validation.json, validation_sector.csv, validation_state.csv,
validation_missing.csv, parse_issues.csv, spot_check_rows.csv, validation_report.md.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pdfplumber

from bhoomiguard.data import sha256_file

from . import parse as P
from .common import CSV_PATH, PDF_PATH, ROOT, SEED, SOURCE_URL, log, save_csv, save_json

COLUMNS = ["serial_no", "project_id", "project_name", "agency", "sector", "state", "is_north_east",
           "date_of_approval", "original_completion", "revised_completion", "anticipated_completion",
           "original_cost_cr", "revised_cost_cr", "anticipated_cost_cr", "cumulative_expenditure_cr",
           "physical_progress_pct", "pdf_page", "printed_page"]
SUM_TOL = 0.015  # Rs crore; printed totals are rounded to 2 decimals
N_SPOT = 10


def provenance() -> dict:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"{PDF_PATH} not found; copy Flashreport_June_2024.pdf there first")
    with pdfplumber.open(str(PDF_PATH)) as pdf:
        n_pages = len(pdf.pages)
    rec = {"file": str(PDF_PATH.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_file(PDF_PATH),
           "size_bytes": PDF_PATH.stat().st_size, "pdf_pages": n_pages, "source_url": SOURCE_URL,
           "title": "MoSPI Flash Report, June 2024: Central Sector Infrastructure Projects Rs.150 crore & above",
           "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "tables_used": {"table1": "PDF pages 3-4", "table2": "PDF pages 5-6",
                           "table6": "PDF pages 14-34 (printed 12-32), codes only",
                           "table7": "PDF pages 35-304 (printed 33-302)"}}
    save_json("provenance.json", rec)
    return rec


def agency_abbreviations(pdf_path) -> set[str]:
    """Short agency names from the 'Abbreviations used in the Report' pages (PDF 305-308)."""
    lines = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for p in range(305, len(pdf.pages) + 1):
            lines += (pdf.pages[p - 1].extract_text() or "").splitlines()
    return {ln.strip() for ln in lines if ln.strip()}


def _compare(df: pd.DataFrame, ref: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by).agg(projects=("serial_no", "size"), original_cost=("original_cost_cr", "sum"),
                           cumulative_expenditure=("cumulative_expenditure_cr", "sum"),
                           anticipated_cost=("anticipated_cost_cr", "sum"),
                           revised_or_original_cost=("revised_or_original", "sum")).reset_index()
    ref = ref[ref.name != "Total"].rename(columns={"name": by})
    m = ref.merge(g, on=by, how="outer", suffixes=("_pdf_table", "_extracted"))
    for c in ("projects", "original_cost", "cumulative_expenditure", "anticipated_cost", "revised_or_original_cost"):
        m[f"{c}_diff"] = m[f"{c}_extracted"] - m[f"{c}_pdf_table"]
        tol = 0 if c == "projects" else SUM_TOL * np.maximum(1, m["projects_extracted"].fillna(1))
        m[f"{c}_match"] = m[f"{c}_diff"].abs() <= tol
    return m


def run() -> dict:
    prov = provenance()
    res = P.parse_pdf(PDF_PATH)
    t7 = res["table7"].copy()
    t6_codes = res["table6_codes"]
    t7["is_north_east"] = t7["project_id"].isin(set(t6_codes["project_id"])).astype(int)
    t7 = t7[COLUMNS]
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    t7.to_csv(CSV_PATH, index=False)
    log.info("wrote %s (%d rows)", CSV_PATH.relative_to(ROOT), len(t7))

    v = t7.copy()
    v["revised_or_original"] = v["revised_cost_cr"].fillna(v["original_cost_cr"])
    sector = _compare(v, res["table1"], "sector")
    state = _compare(v, res["table2"], "state")
    save_csv("validation_sector.csv", sector)
    save_csv("validation_state.csv", state)

    t1_total = res["table1"][res["table1"].name == "Total"].iloc[0].to_dict()
    t7_total = res["table7_total"]
    grand = {k: {"pdf": float(t1_total[k]), "extracted": float(v[c].sum()),
                 "diff": float(v[c].sum() - t1_total[k])}
             for k, c in (("original_cost", "original_cost_cr"), ("cumulative_expenditure", "cumulative_expenditure_cr"),
                          ("anticipated_cost", "anticipated_cost_cr"), ("revised_or_original_cost", "revised_or_original"))}
    grand["projects"] = {"pdf": int(t1_total["projects"]), "extracted": int(len(v)),
                         "diff": int(len(v) - t1_total["projects"])}
    t7_total_check = {k: {"pdf": float(t7_total[k]), "extracted": float(v[c].sum()),
                          "diff": float(v[c].sum() - t7_total[k])}
                      for k, c in (("original_cost", "original_cost_cr"),
                                   ("cumulative_expenditure", "cumulative_expenditure_cr"),
                                   ("anticipated_cost", "anticipated_cost_cr"))}

    ne = v[v.is_north_east == 1]
    t6_total = res["table6_total"]
    t6 = {"codes_in_table6": int(len(t6_codes)), "unique_codes_in_table6": int(t6_codes.project_id.nunique()),
          "table6_codes_found_in_table7": int(t6_codes.project_id.isin(set(v.project_id)).sum()),
          "table6_codes_not_in_table7": sorted(set(t6_codes.project_id) - set(v.project_id)),
          "rows_after_dedup_by_project_id": int(pd.concat([v.project_id, t6_codes.project_id]).nunique()),
          "ne_states_of_matched_rows": ne.state.value_counts().to_dict(),
          "totals": {k: {"pdf_table6": float(t6_total[k]), "extracted_table7_rows": float(ne[c].sum()),
                         "diff": float(ne[c].sum() - t6_total[k])}
                     for k, c in (("original_cost", "original_cost_cr"),
                                  ("cumulative_expenditure", "cumulative_expenditure_cr"),
                                  ("anticipated_cost", "anticipated_cost_cr"))}}

    abbr = agency_abbreviations(PDF_PATH)
    def in_abbr(a: str) -> bool:
        return any(ln == a or ln.endswith(" " + a) for ln in abbr)
    agencies = sorted(v.agency.dropna().unique())
    unknown_agencies = [a for a in agencies if not in_abbr(a)]

    missing = pd.DataFrame({"column": COLUMNS, "missing": [int(v[c].isna().sum()) for c in COLUMNS]})
    save_csv("validation_missing.csv", missing)
    issues = pd.DataFrame(res["issues"], columns=["serial_no", "field", "issue"])
    save_csv("parse_issues.csv", issues)

    date_order = {
        "approval_after_original_completion": int((v.date_of_approval > v.original_completion).sum()),
        "anticipated_before_original_completion": int((v.anticipated_completion < v.original_completion).sum()),
    }
    rng = np.random.default_rng(SEED)
    spot = v.iloc[np.sort(rng.choice(len(v), N_SPOT, replace=False))][
        ["serial_no", "pdf_page", "printed_page", "project_id", "agency", "sector", "state", "date_of_approval",
         "original_completion", "revised_completion", "anticipated_completion", "original_cost_cr",
         "revised_cost_cr", "anticipated_cost_cr", "cumulative_expenditure_cr", "physical_progress_pct",
         "project_name"]]
    save_csv("spot_check_rows.csv", spot)

    out = {
        "pdf_sha256": prov["sha256"],
        "rows": int(len(v)), "serial_min": int(v.serial_no.min()), "serial_max": int(v.serial_no.max()),
        "serials_contiguous": bool((np.sort(v.serial_no.to_numpy()) == np.arange(1, len(v) + 1)).all()),
        "duplicate_project_ids": int(v.project_id.duplicated().sum()),
        "duplicate_serials": int(v.serial_no.duplicated().sum()),
        "duplicate_full_rows": int(v[COLUMNS].duplicated().sum()),
        "missing_values": dict(zip(missing.column, missing.missing)),
        "parse_issue_count": int(len(issues)),
        "parse_issues_by_field": issues.groupby("field").size().to_dict() if len(issues) else {},
        "sector_rows_all_match": bool(sector.filter(like="_match").all(axis=None)),
        "sector_mismatches": sector.loc[~sector.filter(like="_match").all(axis=1), "sector"].tolist(),
        "state_rows_all_match": bool(state.filter(like="_match").all(axis=None)),
        "state_mismatches": state.loc[~state.filter(like="_match").all(axis=1), "state"].tolist(),
        "n_sectors": int(v.sector.nunique()), "n_states": int(v.state.nunique()),
        "n_agencies": int(len(agencies)), "agencies_not_in_abbreviation_list": unknown_agencies,
        "grand_total_vs_table1": grand, "table7_total_row": t7_total_check,
        "table6_overlap": t6, "date_order_checks": date_order,
        "sum_tolerance_rs_crore_per_project": SUM_TOL,
    }
    save_json("validation.json", out)
    _report(out, sector, state, spot, issues)
    return out


def _md_cell(x) -> str:
    return str(x).replace("|", "\\|")


def _report(out: dict, sector: pd.DataFrame, state: pd.DataFrame, spot: pd.DataFrame, issues: pd.DataFrame) -> None:
    L = ["# MoSPI Flash Report June 2024: extraction validation", "",
         "Generated by `research/mospi/extract.py`. Every number below is read from "
         "`results/mospi/validation.json` or the CSVs named.", "",
         f"- PDF SHA-256: `{out['pdf_sha256']}` (`results/mospi/provenance.json`)",
         f"- Rows extracted from Table 7: {out['rows']} (serials {out['serial_min']}-{out['serial_max']}, "
         f"contiguous: {out['serials_contiguous']})",
         f"- Duplicate project IDs: {out['duplicate_project_ids']}; duplicate serials: {out['duplicate_serials']}; "
         f"duplicate rows: {out['duplicate_full_rows']}",
         f"- Sectors: {out['n_sectors']}; states: {out['n_states']}; agencies: {out['n_agencies']}",
         f"- Agencies not found in the report's abbreviation list: {out['agencies_not_in_abbreviation_list'] or 'none'}",
         f"- Sector rows matching Table 1 (count and four cost/expenditure sums): {out['sector_rows_all_match']} "
         f"(mismatches: {out['sector_mismatches'] or 'none'}; `validation_sector.csv`)",
         f"- State rows matching Table 2: {out['state_rows_all_match']} "
         f"(mismatches: {out['state_mismatches'] or 'none'}; `validation_state.csv`)",
         f"- Tolerance for sums: {out['sum_tolerance_rs_crore_per_project']} Rs crore x projects in the group", "",
         "## Grand totals vs Table 1 Total row", "", "| Quantity | PDF | Extracted | Diff |", "|---|---|---|---|"]
    for k, d in out["grand_total_vs_table1"].items():
        L.append(f"| {k} | {d['pdf']} | {d['extracted']:.2f} | {d['diff']:.2f} |")
    L += ["", "## Table 7 Total row", "", "| Quantity | PDF | Extracted | Diff |", "|---|---|---|---|"]
    for k, d in out["table7_total_row"].items():
        L.append(f"| {k} | {d['pdf']} | {d['extracted']:.2f} | {d['diff']:.2f} |")
    t6 = out["table6_overlap"]
    L += ["", "## Table 6 (North-East) overlap", "",
          f"- Project codes in Table 6: {t6['codes_in_table6']} (unique {t6['unique_codes_in_table6']})",
          f"- Of these found in Table 7: {t6['table6_codes_found_in_table7']}; not in Table 7: "
          f"{t6['table6_codes_not_in_table7'] or 'none'}",
          f"- Unique projects after de-duplicating Tables 6+7 by project ID: {t6['rows_after_dedup_by_project_id']}",
          f"- States of the matched rows: {t6['ne_states_of_matched_rows']}", "",
          "| Quantity | Table 6 Total row | Sum over matched Table 7 rows | Diff |", "|---|---|---|---|"]
    for k, d in t6["totals"].items():
        L.append(f"| {k} | {d['pdf_table6']} | {d['extracted_table7_rows']:.2f} | {d['diff']:.2f} |")
    L += ["", "## Missing values per column (`validation_missing.csv`)", "", "| Column | Missing |", "|---|---|"]
    L += [f"| {k} | {n} |" for k, n in out["missing_values"].items()]
    L += ["", "Revised date / revised cost are blank as `(N.A.)` when never revised. "
          "Other blanks are printed blank in the PDF (see parse issues).", "",
          f"## Parse issues ({out['parse_issue_count']}, `parse_issues.csv`)", "",
          "| Serial | Field | Issue |", "|---|---|---|"]
    L += [f"| {r.serial_no} | {r.field} | {_md_cell(r.issue)} |" for r in issues.itertuples()]
    L += ["", f"## Date-order checks", ""] + [f"- {k}: {n}" for k, n in out["date_order_checks"].items()]
    L += ["", "## 10 random rows for spot-checking (seed 42, `spot_check_rows.csv`)", "",
          "| Serial | PDF page | Printed page | ID | Agency | Sector | State | Approval | Orig. compl. | Rev. compl. "
          "| Antic. compl. | Orig. cost | Rev. cost | Antic. cost | Cum. exp. | Progress % |",
          "|" + "---|" * 16]
    for r in spot.itertuples():
        L.append("| " + " | ".join(_md_cell("" if pd.isna(x) else x) for x in (
            r.serial_no, r.pdf_page, r.printed_page, r.project_id, r.agency, r.sector, r.state, r.date_of_approval,
            r.original_completion, r.revised_completion, r.anticipated_completion, r.original_cost_cr,
            r.revised_cost_cr, r.anticipated_cost_cr, r.cumulative_expenditure_cr, r.physical_progress_pct)) + " |")
    from .common import results_dir
    (results_dir() / "validation_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote results/mospi/validation_report.md")
