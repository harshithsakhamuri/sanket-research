"""October 2026 report: provenance, extraction of Table 6 to CSV, validation.

Checks against the report's own tables:
  * Table 1 (ministry x sector): project count, original, revised cost, expenditure;
  * Table 6 sector ``Total (n)`` rows: same four quantities;
  * Table 2 (state-wise): per state, projects whose state is that state or a
    "Multi-States (...)" list containing it, vs the non-"PAN India" rows of Table 2;
  * Table 5 (North-East): every project code is in Table 6 and their values agree.
Optionally compares with a third-party extraction (``paimana_projects_clean.csv`` in the
repo root) if present; that file is not used for anything else.

Outputs (results/mospi/oct2026/): provenance.json, validation.json, validation_ministry_sector.csv,
validation_sector_totals.csv, validation_state.csv, validation_table5.csv, validation_missing.csv,
parse_issues.csv, spot_check_rows.csv, validation_report.md, team_csv_comparison.json;
Data/mospi/mospi_projects_oct2026.csv.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bhoomiguard.data import sha256_file

from . import common
from . import parse_oct2026 as P
from .common import ROOT, SEED, log, save_csv, save_json

SOURCE = "PAIMANA portal (https://paimana-proj.mospi.gov.in), Flash Report October 2026 (492nd), as supplied by the user"
COLUMNS = ["serial_no", "project_code", "project_name", "agency", "ministry", "sector", "state", "is_north_east",
           "date_of_approval", "start_date", "original_completion", "revised_completion", "original_cost_cr",
           "revised_cost_cr", "cumulative_expenditure_cr", "physical_progress_pct", "legacy_ocms_code", "pmgid",
           "pdf_page", "printed_page"]
SUM_TOL = 0.015   # Rs crore per project; printed sums are rounded to 2 decimals
N_SPOT = 10
TEAM_CSV = ROOT / "paimana_projects_clean.csv"
VALUE_FIELDS = ["date_of_approval", "start_date", "original_completion", "revised_completion", "original_cost_cr",
                "revised_cost_cr", "cumulative_expenditure_cr", "physical_progress_pct", "agency"]


def _study():
    return common.STUDIES["oct2026"]


def provenance(n_pages: int) -> dict:
    pdf = _study().pdf_path
    rec = {"file": common._rel(pdf), "sha256": sha256_file(pdf), "size_bytes": pdf.stat().st_size,
           "pdf_pages": n_pages, "source": SOURCE,
           "title": "PAIMANA Flash Report, October 2026: Central Sector Infrastructure Projects Rs.150 crore & above",
           "report_month": "2026-10", "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "tables_used": {"table1": "PDF pages 24-25", "table2": "PDF pages 27-35",
                           "table5": "PDF pages 43-54 (North-East)", "table6": "PDF pages 56-157 (all ongoing)"}}
    save_json("provenance.json", rec)
    return rec


def _diff_frame(g: pd.DataFrame, ref: pd.DataFrame, keys: list[str], pairs: dict[str, str]) -> pd.DataFrame:
    m = ref.merge(g, on=keys, how="outer", indicator=True)
    ok = m["_merge"] == "both"
    for ext, pdf_col in pairs.items():
        m[f"{ext}_diff"] = m[ext] - m[pdf_col]
        tol = 0 if ext == "n" else SUM_TOL * np.maximum(1, m["n"].fillna(1))
        m[f"{ext}_match"] = ok & (m[f"{ext}_diff"].abs() <= tol)
    return m.drop(columns="_merge")


def _states_of(s: str) -> list[str]:
    m = re.fullmatch(r"Multi-States \((.*)\)", s)
    return [x.strip() for x in m.group(1).split(",")] if m else [s]


def run() -> dict:
    st = _study()
    if not st.pdf_path.is_file():
        raise FileNotFoundError(f"{st.pdf_path} not found")
    res = P.parse_pdf(st.pdf_path)
    prov = provenance(res["n_pages"])
    t6 = res["table6"].copy()
    t5 = res["table5"]
    t6["is_north_east"] = t6["project_code"].isin(set(t5["project_code"])).astype(int)
    t6 = t6[COLUMNS]
    st.csv_path.parent.mkdir(parents=True, exist_ok=True)
    t6.to_csv(st.csv_path, index=False)
    log.info("wrote %s (%d rows)", common._rel(st.csv_path), len(t6))

    agg = dict(n=("serial_no", "size"), oc=("original_cost_cr", "sum"), rc=("revised_cost_cr", "sum"),
               ex=("cumulative_expenditure_cr", "sum"))
    pairs = {"n": "projects", "oc": "original_cost", "rc": "revised_cost", "ex": "cumulative_expenditure"}
    t1 = res["table1"]
    t1_rows = t1[(t1.sector != "Total") & (t1.ministry != "ALL")]
    ms = _diff_frame(t6.groupby(["ministry", "sector"]).agg(**agg).reset_index(), t1_rows, ["ministry", "sector"], pairs)
    save_csv("validation_ministry_sector.csv", ms)
    tt = _diff_frame(t6.groupby(["ministry", "sector"]).agg(**agg).reset_index(), res["table6_totals"],
                     ["ministry", "sector"], pairs)
    save_csv("validation_sector_totals.csv", tt)
    grand_row = t1[t1.ministry == "ALL"].iloc[0]
    grand = {k: {"pdf": float(grand_row[pc]), "extracted": float(t6[c].sum()), "diff": float(t6[c].sum() - grand_row[pc])}
             for k, (c, pc) in {"original_cost": ("original_cost_cr", "original_cost"),
                                "revised_cost": ("revised_cost_cr", "revised_cost"),
                                "cumulative_expenditure": ("cumulative_expenditure_cr", "cumulative_expenditure")}.items()}
    grand["projects"] = {"pdf": int(grand_row["projects"]), "extracted": int(len(t6)),
                         "diff": int(len(t6) - grand_row["projects"])}

    # Table 2: state rows (multi-state projects count once in each state they list)
    t2 = res["table2"]
    rows2 = t2[(t2.sector.str.strip() != "Total") & ~t2.pan_india]
    ref2 = rows2.groupby("state").agg(projects=("projects", "sum"), original_cost=("original_cost", "sum"),
                                      revised_cost=("revised_cost", "sum"),
                                      cumulative_expenditure=("cumulative_expenditure", "sum")).reset_index()
    ex = [(s, r.original_cost_cr, r.revised_cost_cr, r.cumulative_expenditure_cr)
          for r in t6.itertuples() for s in _states_of(r.state)]
    g2 = (pd.DataFrame(ex, columns=["state", "oc", "rc", "ex"]).groupby("state")
          .agg(n=("oc", "size"), oc=("oc", "sum"), rc=("rc", "sum"), ex=("ex", "sum")).reset_index())
    g2 = g2[g2.state != "PAN India"]
    state = _diff_frame(g2, ref2[ref2.state != ""], ["state"], pairs)
    save_csv("validation_state.csv", state)
    pan_rows_t2 = int(t2.loc[t2.pan_india & (t2.sector.str.strip() != "Total"), "projects"].sum())
    pan_only_groups = t2.loc[(t2.state == "") & (t2.sector.str.strip() == "Total"), "projects"].tolist()

    # Table 5 vs Table 6 values
    m5 = t5.merge(res["table6"], on="project_code", suffixes=("_t5", "_t6"))
    t5rows = []
    for f in VALUE_FIELDS:
        a, b = m5[f + "_t5"], m5[f + "_t6"]
        if a.dtype.kind == "f":
            same = np.isclose(a, b, atol=0.05) | (a.isna() & b.isna())
        else:
            same = (a == b) | (a.isna() & b.isna())
        t5rows.append({"field": f, "n_compared": int(len(m5)), "n_differ": int((~same).sum()),
                       "serials_differ": m5.loc[~same, "serial_no_t6"].astype(int).tolist()})
    t5v = pd.DataFrame(t5rows)
    save_csv("validation_table5.csv", t5v)

    missing = pd.DataFrame({"column": COLUMNS, "missing": [int(t6[c].isna().sum()) for c in COLUMNS]})
    save_csv("validation_missing.csv", missing)
    issues = pd.DataFrame(res["issues"] + res["issues_table5"], columns=["serial_no", "field", "issue"])
    save_csv("parse_issues.csv", issues)

    R = "2026-10"
    nr = t6.revised_completion.isna()
    date_checks = {
        "approval_after_original_completion": int((t6.date_of_approval > t6.original_completion).sum()),
        "approval_after_original_completion_serials":
            t6.loc[t6.date_of_approval > t6.original_completion, "serial_no"].tolist(),
        "original_completion_before_1950_serials": t6.loc[t6.original_completion < "1950", "serial_no"].tolist(),
        "revised_before_original": int((t6.revised_completion < t6.original_completion).sum()),
        "revised_completion_printed": int((~nr).sum()),
        "no_revised_completion": int(nr.sum()),
        "no_revised_and_original_before_report_month": int((nr & (t6.original_completion < R)).sum()),
        "expected_completion_before_report_month": int((t6.revised_completion.fillna(t6.original_completion) < R).sum()),
        "missing_approval_date_serials": t6.loc[t6.date_of_approval.isna(), "serial_no"].tolist(),
    }
    rng = np.random.default_rng(SEED)
    spot = t6.iloc[np.sort(rng.choice(len(t6), N_SPOT, replace=False))][
        ["serial_no", "pdf_page", "printed_page", "project_code", "agency", "ministry", "sector", "state",
         "date_of_approval", "start_date", "original_completion", "revised_completion", "original_cost_cr",
         "revised_cost_cr", "cumulative_expenditure_cr", "physical_progress_pct", "project_name"]]
    save_csv("spot_check_rows.csv", spot)

    match_cols = lambda d: d.filter(like="_match")  # noqa: E731
    out = {
        "pdf_sha256": prov["sha256"], "rows": int(len(t6)),
        "serial_min": int(t6.serial_no.min()), "serial_max": int(t6.serial_no.max()),
        "serials_contiguous": bool((np.sort(t6.serial_no.to_numpy()) == np.arange(1, len(t6) + 1)).all()),
        "duplicate_project_codes": int(t6.project_code.duplicated().sum()),
        "duplicate_serials": int(t6.serial_no.duplicated().sum()),
        "missing_values": dict(zip(missing.column, missing.missing)),
        "parse_issue_count": int(len(issues)),
        "n_ministries": int(t6.ministry.nunique()), "n_sectors": int(t6.sector.nunique()),
        "n_states": int(t6.state.nunique()), "n_agencies": int(t6.agency.nunique()),
        "ministry_sector_cells": int(len(ms)),
        "ministry_sector_all_match_table1": bool(match_cols(ms).all(axis=None)),
        "sector_total_rows": int(len(res["table6_totals"])),
        "sector_totals_all_match": bool(match_cols(tt).all(axis=None)),
        "grand_total_vs_table1": grand,
        "states_compared_with_table2": int(len(state)),
        "state_rows_all_match_table2": bool(match_cols(state).all(axis=None)),
        "state_mismatches": state.loc[~match_cols(state).all(axis=1), "state"].tolist(),
        "table2_pan_india_rows_sum": pan_rows_t2,
        "table2_unnamed_pan_only_group_totals": pan_only_groups,
        "pan_india_projects_in_table6": int((t6.state == "PAN India").sum()),
        "table5_projects": int(len(t5)), "table5_codes_in_table6": int(t5.project_code.isin(set(t6.project_code)).sum()),
        "table5_value_fields_differing": {r.field: r.n_differ for r in t5v.itertuples()},
        "is_north_east": int(t6.is_north_east.sum()),
        "date_checks": date_checks, "sum_tolerance_rs_crore_per_project": SUM_TOL,
    }
    save_json("validation.json", out)
    team = compare_team_csv(res["table6"])
    _report(out, spot, issues, team)
    return out


def compare_team_csv(t6: pd.DataFrame) -> dict | None:
    """Diagnostic only: compare a third-party CSV (if present) with this extraction, by serial."""
    if not TEAM_CSV.is_file():
        return None
    c = pd.read_csv(TEAM_CSV, dtype=str)
    c["sl"] = c.sl_no.astype(int)
    ym = lambda s: pd.to_datetime(s, errors="coerce").dt.strftime("%Y-%m")  # noqa: E731
    m = t6.merge(c, left_on="serial_no", right_on="sl", suffixes=("", "_team"))
    pairs = {"date_of_approval": ("approval_date", ym), "start_date": ("revised_approval_date", ym),
             "original_completion": ("original_doc", ym), "revised_completion": ("revised_doc", ym),
             "original_cost_cr": ("original_cost_cr_team", float), "revised_cost_cr": ("revised_cost_cr_team", float),
             "cumulative_expenditure_cr": ("cumulative_expenditure_cr_team", float),
             "physical_progress_pct": ("physical_progress_pct_team", float),
             "ministry": ("ministry_team", str), "sector": ("sector_team", str), "state": ("state_team", str),
             "agency": ("agency_team", str), "project_code": ("project_code_team", str)}
    diffs = {}
    for a, (b, conv) in pairs.items():
        if conv is float:
            same = np.isclose(m[a].astype(float), m[b].astype(float), atol=0.005)
        elif conv is str:
            same = m[a].fillna("") == m[b].fillna("")
        else:
            same = m[a].fillna("") == conv(m[b]).fillna("")
        diffs[a] = {"n_differ": int((~same).sum()), "serials": m.loc[~same, "serial_no"].astype(int).tolist()}
    dropped = sorted(set(t6.serial_no) - set(c.sl))
    out = {"file": TEAM_CSV.name, "sha256": sha256_file(TEAM_CSV), "rows": int(len(c)),
           "serials_in_report_missing_from_file": dropped,
           "dropped_rows": t6[t6.serial_no.isin(dropped)][["serial_no", "project_code", "date_of_approval",
                                                           "original_completion", "revised_completion"]]
           .to_dict(orient="records"),
           "rows_compared": int(len(m)), "field_differences": diffs,
           "note": "team column 'revised_approval_date' corresponds to the report's '(Start Date)' column"}
    save_json("team_csv_comparison.json", out)
    return out


def _md(x) -> str:
    return str(x).replace("|", "\\|")


def _report(out: dict, spot: pd.DataFrame, issues: pd.DataFrame, team: dict | None) -> None:
    g = out["grand_total_vs_table1"]
    dc = out["date_checks"]
    L = ["# PAIMANA Flash Report October 2026: extraction validation", "",
         "Generated by `research/mospi/extract_oct2026.py`. Every number is read from "
         "`results/mospi/oct2026/validation.json` or the CSVs named.", "",
         f"- PDF SHA-256: `{out['pdf_sha256']}` (`provenance.json`)",
         f"- Projects extracted from Table 6: {out['rows']} (serials {out['serial_min']}-{out['serial_max']}, "
         f"contiguous: {out['serials_contiguous']}); duplicate codes {out['duplicate_project_codes']}, "
         f"duplicate serials {out['duplicate_serials']}; parse issues {out['parse_issue_count']}",
         f"- Ministries {out['n_ministries']}, sectors {out['n_sectors']}, states {out['n_states']}, "
         f"agencies {out['n_agencies']}",
         f"- Ministry x sector cells matching Table 1 (count, original, revised cost, expenditure): "
         f"{out['ministry_sector_all_match_table1']} ({out['ministry_sector_cells']} cells, "
         "`validation_ministry_sector.csv`)",
         f"- Table 6 sector Total rows matching the extracted rows: {out['sector_totals_all_match']} "
         f"({out['sector_total_rows']} rows, `validation_sector_totals.csv`)",
         f"- States matching Table 2 (multi-state projects counted in each listed state; PAN-India rows "
         f"excluded): {out['state_rows_all_match_table2']} ({out['states_compared_with_table2']} states; "
         f"mismatches: {out['state_mismatches'] or 'none'}; `validation_state.csv`)",
         f"- Table 5 (North-East): {out['table5_projects']} projects, {out['table5_codes_in_table6']} found in "
         f"Table 6; value fields differing: {out['table5_value_fields_differing']} (`validation_table5.csv`)", "",
         "## Grand totals vs Table 1", "", "| Quantity | PDF | Extracted | Diff |", "|---|---|---|---|"]
    for k, d in g.items():
        L.append(f"| {k} | {d['pdf']} | {d['extracted']:.2f} | {d['diff']:.2f} |")
    L += ["", "## Date checks", ""] + [f"- {k}: {_md(v)}" for k, v in dc.items()]
    L += ["", "## Missing values (`validation_missing.csv`)", "", "| Column | Missing |", "|---|---|"]
    L += [f"| {k} | {n} |" for k, n in out["missing_values"].items()]
    L += ["", "Revised completion is blank when printed `(-)`; approval date is blank when printed `NA`. "
          "Legacy OCMS code and PMGID are printed `(-)` for every project.", "",
          f"## Parse issues ({out['parse_issue_count']}, `parse_issues.csv`)", ""]
    L += [f"- {_md(r.serial_no)} {_md(r.field)}: {_md(r.issue)}" for r in issues.itertuples()] or ["- none"]
    L += ["", "## 10 random rows for spot-checking (seed 42, `spot_check_rows.csv`)", "",
          "| Serial | PDF page | Printed page | Code | Agency | State | Approval | Start | Orig. DoC | Rev. DoC "
          "| Orig. cost | Rev. cost | Cum. exp. | Progress % |", "|" + "---|" * 14]
    for r in spot.itertuples():
        L.append("| " + " | ".join(_md("" if pd.isna(x) else x) for x in (
            r.serial_no, r.pdf_page, r.printed_page, r.project_code, r.agency, r.state, r.date_of_approval,
            r.start_date, r.original_completion, r.revised_completion, r.original_cost_cr, r.revised_cost_cr,
            r.cumulative_expenditure_cr, r.physical_progress_pct)) + " |")
    if team:
        L += ["", f"## Third-party CSV `{team['file']}` (diagnostic only; `team_csv_comparison.json`)", "",
              f"- Rows: {team['rows']}; report serials missing from it: {team['serials_in_report_missing_from_file']}",
              f"- Rows compared: {team['rows_compared']}"]
        L += [f"- {k}: {v['n_differ']} differ {v['serials'][:12] if v['n_differ'] else ''}"
              for k, v in team["field_differences"].items()]
        L += [f"- Note: {team['note']}"]
    (common.results_dir() / "validation_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote %s", common._rel(common.results_dir() / "validation_report.md"))
