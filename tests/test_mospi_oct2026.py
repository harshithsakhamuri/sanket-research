"""October 2026 PAIMANA study: parser (rows, fields, validation against the report's own
tables), the target rule (past-deadline projects are never "on time"), the leakage rule and
the study switch.

Runs on the real report at Data/mospi/FlashReport_October_2026.pdf; PDF tests are skipped if
it is absent. Expected field values are read off the PDF (Table 6, PDF pages 56, 91, 94; Table 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.mospi import common
from research.mospi import dataset_oct2026 as D
from research.mospi import parse_oct2026 as P

PDF = common.STUDIES["oct2026"].pdf_path
needs_pdf = pytest.mark.skipif(not PDF.is_file(), reason="October 2026 PDF not present")


# ---------------------------------------------------------------- unit
@pytest.mark.parametrize("raw,expected", [("03/2023", "2023-03"), ("12/1995", "1995-12"), ("-", None),
                                          ("NA", None), (None, None)])
def test_parse_mmyyyy(raw, expected):
    assert P.parse_mmyyyy(raw) == expected


@pytest.mark.parametrize("raw", ["13/2020", "3/2020", "2020-03", "May-23"])
def test_parse_mmyyyy_rejects(raw):
    with pytest.raises(ValueError):
        P.parse_mmyyyy(raw)


def test_block_regexes():
    assert P.CODE_RE.match("(612786)").group(1) == "612786"
    assert not P.CODE_RE.match("(61278)")
    assert P.LEGACY_RE.match("(-) (-)")
    assert P.TOTAL_RE.match("Total (25)").group(1) == "25"


def test_safe_label_is_character_substitution():
    assert D.safe_label("Airport Authority of India [AAI]") == "Airport Authority of India (AAI)"
    assert D.safe_label("Multi-States (Bihar, Jharkhand)") == "Multi-States (Bihar; Jharkhand)"
    assert D.safe_label("plain") == "plain"


# ---------------------------------------------------------------- real PDF
@pytest.fixture(scope="module")
def parsed():
    if not PDF.is_file():
        pytest.skip("October 2026 PDF not present")
    return P.parse_pdf(PDF)


@needs_pdf
def test_all_projects_extracted(parsed):
    t6 = parsed["table6"]
    assert len(t6) == 1862 and t6.serial_no.tolist() == list(range(1, 1863))
    assert t6.project_code.notna().all() and t6.project_code.is_unique
    assert t6.agency.notna().all() and t6.state.notna().all()
    assert parsed["issues"] == [] and parsed["issues_table5"] == []


@needs_pdf
def test_first_project_fields(parsed):
    r = parsed["table6"].set_index("serial_no").loc[1]
    assert (r.ministry, r.sector, r.project_code, r.agency, r.state) == (
        "Ministry of Civil Aviation", "Aviation & Aviation Infrastructure", "612786",
        "Airport Authority of India [AAI]", "Andhra Pradesh")
    assert (r.date_of_approval, r.start_date, r.original_completion, r.revised_completion) == (
        "2023-03", "2024-01", "2026-01", "2026-10")
    assert (r.original_cost_cr, r.revised_cost_cr, r.cumulative_expenditure_cr, r.physical_progress_pct) == (
        265.91, 265.91, 208.80, 95.00)
    assert r.pdf_page == 56 and r.printed_page == 55


@needs_pdf
def test_tricky_rows(parsed):
    t = parsed["table6"].set_index("serial_no")
    r737 = t.loc[737]   # extra bracketed line before the agency; long multi-state name
    assert r737.agency == "CAO/C/NCR NCR mor" and r737.project_code == "617283"
    assert "(PB#34/CR/2023-24)" in r737.project_name
    assert r737.state == "Multi-States (Madhya Pradesh, Uttar Pradesh)" and pd.isna(r737.revised_completion)
    r786 = t.loc[786]   # approval printed NA
    assert pd.isna(r786.date_of_approval) and r786.start_date == "2021-07"
    assert t.loc[578].original_completion == "1900-01"          # printed as 01/1900 in the report
    assert t.loc[270].agency == "Kochi Metro Rail Limited (KMRL)" and t.loc[270].project_code == "702664"


@needs_pdf
def test_matches_table1_and_sector_totals(parsed):
    t6, t1 = parsed["table6"], parsed["table1"]
    g = t6.groupby(["ministry", "sector"]).agg(n=("serial_no", "size"), oc=("original_cost_cr", "sum"),
                                               rc=("revised_cost_cr", "sum"), ex=("cumulative_expenditure_cr", "sum"))
    ref = t1[(t1.sector != "Total") & (t1.ministry != "ALL")].set_index(["ministry", "sector"])
    assert set(g.index) == set(ref.index)
    ref = ref.loc[g.index]
    assert (g.n.to_numpy() == ref.projects.to_numpy()).all()
    for a, b in (("oc", "original_cost"), ("rc", "revised_cost"), ("ex", "cumulative_expenditure")):
        assert np.allclose(g[a], ref[b], atol=0.01 * g.n)
    tot = parsed["table6_totals"].set_index(["ministry", "sector"]).loc[g.index]
    assert (tot.projects.to_numpy() == g.n.to_numpy()).all()
    grand = t1[t1.ministry == "ALL"].iloc[0]
    assert grand.projects == 1862 and abs(t6.original_cost_cr.sum() - grand.original_cost) < 0.01


@needs_pdf
def test_table5_is_subset_with_same_values(parsed):
    t5, t6 = parsed["table5"], parsed["table6"]
    assert len(t5) == 219 and set(t5.project_code) <= set(t6.project_code)
    m = t5.merge(t6, on="project_code", suffixes=("_5", "_6"))
    for f in ("original_completion", "revised_completion", "original_cost_cr", "cumulative_expenditure_cr"):
        a, b = m[f + "_5"], m[f + "_6"]
        assert ((a == b) | (a.isna() & b.isna())).all(), f


# ---------------------------------------------------------------- target rule
def _frame(rows):
    base = {"serial_no": 1, "project_code": "000001", "project_name": "x", "agency": "A", "ministry": "M",
            "sector": "S", "state": "Assam", "is_north_east": 1, "date_of_approval": "2020-01", "start_date": "2020-02",
            "original_cost_cr": 200.0, "revised_cost_cr": 200.0, "cumulative_expenditure_cr": 10.0,
            "physical_progress_pct": 5.0, "legacy_ocms_code": None, "pmgid": None, "pdf_page": 56, "printed_page": 55}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_target_rule(tmp_path):
    rows = [
        {"original_completion": "2023-03", "revised_completion": None},       # past deadline, no revision -> 1
        {"original_completion": "2027-03", "revised_completion": None},       # not yet due, no revision -> 0
        {"original_completion": "2027-03", "revised_completion": "2028-01"},  # revised later -> 1
        {"original_completion": "2028-01", "revised_completion": "2027-06"},  # revised earlier, future -> 0
        {"original_completion": "2026-06", "revised_completion": "2025-01"},  # revised earlier, already passed -> 1
        {"original_completion": "2026-10", "revised_completion": None},       # due this month, not moved -> 0
    ]
    p = tmp_path / "x.csv"
    _frame(rows).to_csv(p, index=False)
    df = D.load(p)
    assert df.delayed.tolist() == [1, 0, 1, 0, 1, 0]
    assert df.time_overrun_months.tolist() == [43, 0, 10, -7, 4, 0]
    assert df.overrun_lower_bound.tolist() == [1, 0, 0, 0, 1, 0]
    assert ((df.time_overrun_months > 0) == (df.delayed == 1)).all()


@pytest.mark.skipif(not common.STUDIES["oct2026"].csv_path.is_file(), reason="extracted CSV not present")
def test_no_past_deadline_project_is_on_time():
    df = D.load()
    past = df.original_completion < D.REPORT_MONTH
    assert (df.loc[past, "delayed"] == 1).all()
    assert len(D.modelling_frame(df)) == len(df)


def test_sanction_features_exclude_forbidden():
    assert not set(D.SANCTION_FEATURES) & D.FORBIDDEN
    for col in ("revised_completion", "expected_completion", "revised_cost_cr", "cumulative_expenditure_cr",
                "physical_progress_pct", "start_date", "due_by_report_date", "time_overrun_months"):
        assert col in D.FORBIDDEN
    df = pd.DataFrame({c: [0] for c in D.SANCTION_FEATURES + ["revised_completion", "physical_progress_pct"]})
    with pytest.raises(ValueError):
        D.features(df, D.SANCTION_FEATURES + ["revised_completion"])
    with pytest.raises(ValueError):
        D.features(df, D.SANCTION_FEATURES + ["physical_progress_pct"])
    D.features(df, D.SANCTION_FEATURES + ["physical_progress_pct"], status_aware=True)


# ---------------------------------------------------------------- study switch
def test_study_switch_paths_and_default():
    assert common.current().name == "june2024"
    assert common.results_dir() == common.RESULTS
    try:
        common.use("oct2026")
        assert common.results_dir() == common.RESULTS / "oct2026"
        assert common.dataset().REPORT_MONTH == "2026-10"
        common.use("oct2026_nyd")
        assert common.results_dir() == common.RESULTS / "oct2026_not_yet_due"
    finally:
        common.use("june2024")
    assert common.dataset().REPORT_MONTH == "2024-06"
    with pytest.raises(KeyError):
        common.use("nope")


# ---------------------------------------------------------------- conformal independence
@pytest.mark.parametrize("study", sorted(common.STUDIES))
def test_calibrator_chosen_without_validation(study):
    """The validation split calibrates the conformal quantile and the threshold, so it must play no
    part in choosing the calibrator: the choice is the lower training-split out-of-fold Brier."""
    import json
    path = common.STUDIES[study].results / "calibration.json"
    if not path.is_file():
        pytest.skip(f"{study} results not present")
    c = json.loads(path.read_text(encoding="utf-8"))
    assert "validation not used" in c["rule"]
    assert c["chosen"] == min(c["train_oof"], key=lambda k: c["train_oof"][k]["brier"])
    conf = json.loads((path.parent / "conformal.json").read_text(encoding="utf-8"))
    assert conf["calibration_set"] == "validation split"


def test_label_recomputed_independently():
    """Delayed iff max(revised-or-original month, report month) is later than the original month."""
    df = D.load()
    ym = lambda s: int(s[:4]) * 12 + int(s[5:7])  # noqa: E731
    r = ym(D.REPORT_MONTH)
    exp = df["revised_completion"].where(df["revised_completion"].notna(), df["original_completion"])
    y = [float(max(ym(e), r) > ym(o)) for e, o in zip(exp, df["original_completion"])]
    assert np.array_equal(np.array(y), df["delayed"].to_numpy())
    nyd = df[df["original_completion"] > D.REPORT_MONTH]
    assert (len(nyd), int(nyd["delayed"].sum())) == (806, 135)
