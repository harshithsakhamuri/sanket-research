"""MoSPI study: PDF parser (row count, date and cost parsing) and the leakage rule.

Runs on the real report at Data/mospi/Flashreport_June_2024.pdf; skipped if it is absent.
Expected values below are read off the PDF (Table 7, PDF pages 35 and 69; Table 1 total row).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.mospi import dataset as D
from research.mospi import parse as P
from research.mospi.common import PDF_PATH

needs_pdf = pytest.mark.skipif(not PDF_PATH.is_file(), reason="MoSPI PDF not present")


# ---------------------------------------------------------------- unit: value parsers
@pytest.mark.parametrize("raw,expected", [("10/2013", "2013-10"), ("9/2018", "2018-09"), ("May-23", "2023-05"),
                                          ("Dec-21", "2021-12"), ("N.A.", None), ("", None)])
def test_parse_month_year(raw, expected):
    assert P.parse_month_year(raw) == expected


@pytest.mark.parametrize("raw", ["13/2020", "2020-01", "Foo-23"])
def test_parse_month_year_rejects_bad(raw):
    with pytest.raises(ValueError):
        P.parse_month_year(raw)


@pytest.mark.parametrize("raw,expected", [("417.23", 417.23), ("1,718.59", 1718.59), ("21,448.42", 21448.42),
                                          ("1,674,47.00", 167447.0), ("N.A.", None), ("0.00", 0.0)])
def test_parse_number(raw, expected):
    assert P.parse_number(raw) == expected


def test_strip_brackets():
    assert P.strip_brackets("(707.73)") == ("round", "707.73")
    assert P.strip_brackets("{6/2023}") == ("curly", "6/2023")
    assert P.strip_brackets("417.23") == ("plain", "417.23")
    assert P.strip_brackets("{}") == ("curly", "")


def test_months_between():
    assert P.months_between("2018-09", "2023-06") == 57
    assert P.months_between("2024-06", "2024-05") == -1
    assert P.months_between(None, "2024-05") is None


# ---------------------------------------------------------------- real PDF
@pytest.fixture(scope="module")
def parsed():
    if not PDF_PATH.is_file():
        pytest.skip("MoSPI PDF not present")
    return P.parse_pdf(PDF_PATH)


@needs_pdf
def test_row_count_and_serials(parsed):
    t7 = parsed["table7"]
    assert len(t7) == 1810
    assert t7.serial_no.tolist() == list(range(1, 1811))
    assert t7.project_id.is_unique and t7.project_id.notna().all()
    total = parsed["table1"].set_index("name").loc["Total"]
    assert int(total["projects"]) == len(t7)


@needs_pdf
def test_first_project_fields(parsed):
    r = parsed["table7"].set_index("serial_no").loc[1]
    assert (r.state, r.sector, r.agency, r.project_id) == ("ANDAMAN AND NICOBAR ISLANDS", "CIVIL AVIATION", "AAI",
                                                           "N04000073")
    assert (r.date_of_approval, r.original_completion, r.revised_completion, r.anticipated_completion) == (
        "2013-10", "2018-09", "2023-05", "2023-06")
    assert (r.original_cost_cr, r.revised_cost_cr, r.anticipated_cost_cr) == (417.23, 707.73, 707.73)
    assert (r.cumulative_expenditure_cr, r.physical_progress_pct) == (697.52, 100.0)
    assert r.pdf_page == 35 and r.printed_page == 33


@needs_pdf
def test_na_and_wrapped_rows(parsed):
    t = parsed["table7"].set_index("serial_no")
    r2 = t.loc[2]  # "(N.A.)" revised date and revised cost
    assert r2.sector == "RAILWAYS" and pd.isna(r2.revised_completion) and pd.isna(r2.revised_cost_cr)
    assert r2.anticipated_completion == "2025-03" and r2.anticipated_cost_cr == 235.72
    r223 = t.loc[223]  # original completion printed blank; Indian digit grouping in costs
    assert pd.isna(r223.original_completion) and r223.date_of_approval == "1997-04"
    assert r223.anticipated_cost_cr == 614.45 and r223.project_id == "220100257"


@needs_pdf
def test_sector_and_state_totals_match_summary_tables(parsed):
    t7 = parsed["table7"]
    for ref, by in ((parsed["table1"], "sector"), (parsed["table2"], "state")):
        ref = ref[ref.name != "Total"].set_index("name")
        g = t7.groupby(by).agg(n=("serial_no", "size"), oc=("original_cost_cr", "sum"),
                               ac=("anticipated_cost_cr", "sum"), ex=("cumulative_expenditure_cr", "sum"))
        assert set(g.index) == set(ref.index)
        assert (g.n == ref.projects.loc[g.index]).all()
        for col, rc in (("oc", "original_cost"), ("ac", "anticipated_cost"), ("ex", "cumulative_expenditure")):
            assert np.allclose(g[col], ref[rc].loc[g.index], atol=0.01 * g.n)


@needs_pdf
def test_table6_subset_of_table7(parsed):
    codes = set(parsed["table6_codes"].project_id)
    assert len(codes) == len(parsed["table6_codes"]) == 225
    assert codes <= set(parsed["table7"].project_id)


# ---------------------------------------------------------------- target and leakage rule
def test_sanction_features_exclude_forbidden():
    assert not set(D.SANCTION_FEATURES) & D.FORBIDDEN
    for col in ("revised_completion", "anticipated_completion", "revised_cost_cr", "anticipated_cost_cr",
                "cumulative_expenditure_cr", "physical_progress_pct", "expenditure_share", "time_overrun_months",
                "due_by_report_date"):
        assert col in D.FORBIDDEN


def test_features_raises_on_leaking_column():
    df = pd.DataFrame({c: [0] for c in D.SANCTION_FEATURES + ["anticipated_completion", "physical_progress_pct"]})
    with pytest.raises(ValueError):
        D.features(df, D.SANCTION_FEATURES + ["anticipated_completion"])
    with pytest.raises(ValueError):
        D.features(df, D.SANCTION_FEATURES + ["physical_progress_pct"])
    # the status-aware variant may add progress, but never anticipated dates
    D.features(df, D.SANCTION_FEATURES + ["physical_progress_pct"], status_aware=True)
    with pytest.raises(ValueError):
        D.features(df, D.SANCTION_FEATURES + ["anticipated_completion"], status_aware=True)


@pytest.mark.skipif(not D.CSV_PATH.is_file(), reason="extracted CSV not present")
def test_target_definition_on_csv():
    df = D.load()
    m = D.modelling_frame(df)
    assert m.delayed.notna().all()
    assert ((m.time_overrun_months > 0) == (m.delayed == 1)).all()
    assert len(df) - len(m) == int((df.original_completion.isna() | df.anticipated_completion.isna()).sum())


def test_preprocessing_inside_pipeline():
    from research.mospi.experiments import make_model
    pipe = make_model("lr", D.SANCTION_FEATURES)
    assert [n for n, _ in pipe.steps] == ["prep", "clf"]
    cols = {c for _, _, cs in pipe.named_steps["prep"].transformers for c in cs}
    assert cols == set(D.SANCTION_FEATURES)


# ---------------------------------------------------------------- unit: finite-sample coverage check
def test_coverage_null_matches_simulated_split_conformal():
    """The beta-binomial reference used by conformal_check.json matches SplitConformal on exchangeable data."""
    from bhoomiguard.conformal import SplitConformal
    from research.mospi.experiments import _null_summary, conformal_rank, coverage_null

    n_cal, n_test, alpha = 40, 30, 0.1
    pmf = coverage_null(n_cal, alpha, n_test)
    assert pmf.sum() == pytest.approx(1.0)
    r = conformal_rank(n_cal, alpha)
    assert r >= np.ceil((n_cal + 1) * (1 - alpha))          # never below the finite-sample rank: valid
    mean = (np.arange(n_test + 1) * pmf).sum() / n_test
    assert mean == pytest.approx(r / (n_cal + 1))
    assert mean >= 1 - alpha
    rng = np.random.default_rng(42)
    covered = []
    for _ in range(4000):
        p = rng.uniform(size=n_cal + n_test)
        y = (rng.uniform(size=p.size) < p).astype(int)
        sc = SplitConformal.fit(p[:n_cal], y[:n_cal], alpha)
        covered.append(round(sc.evaluate(p[n_cal:], y[n_cal:])["coverage"] * n_test))
    sim = np.bincount(covered, minlength=n_test + 1) / len(covered)
    assert np.abs(np.cumsum(sim) - np.cumsum(pmf)).max() < 0.03
    s = _null_summary(pmf, int(round(mean * n_test)))
    assert s["range95_low"] <= mean <= s["range95_high"]
    assert 0 < s["p_at_most_observed"] < 1
