"""Paper tables for the official MoSPI reports (research/mospi/paper.py) and the report metadata.

Skipped when the MoSPI studies have not been run (results/mospi/paper_tables.json absent).
"""
from __future__ import annotations

import json

import pytest

from research.mospi import common, paper

HAVE = (paper.OUT_DIR / "paper_tables.json").is_file()
needs_results = pytest.mark.skipif(not HAVE, reason="MoSPI studies not run")
OCT_PDF = common.STUDIES["oct2026"].pdf_path


@needs_results
def test_paper_tables_match_fresh_render():
    for name, text in paper.render_all().items():
        assert (paper.OUT_DIR / name).read_text(encoding="utf-8") == text, name


@needs_results
def test_every_cell_has_a_source():
    d = paper.build()
    for t in ("table_sources", "table_results"):
        for r in d[t]["rows"]:
            for col, c in r["cells"].items():
                assert c["display"], (t, r["label"], col)
                if c["value"] is None:      # only the undefined calendar rule on not-yet-due projects
                    assert t == "table_results" and col == "oct2026_nyd" and "rule" in r["label"]
                else:
                    assert c["sources"], (t, r["label"], col)
    assert all(f["sources"] for f in d["facts"])


@needs_results
def test_row_labels_are_unique():
    """Consumers (README results block, the app's evidence page) look table rows up by stripped label."""
    d = paper.build()
    for t in paper.TABLE_KEYS:
        labels = [r["label"].strip() for r in d[t]["rows"]]
        assert len(labels) == len(set(labels)), t


@needs_results
def test_extraction_reproduces_report_totals():
    rows = {r["label"]: r["cells"] for r in paper.table_sources()}
    assert rows["Totals match the report"]["june2024"]["display"] == "sectors, states"
    assert rows["Totals match the report"]["oct2026"]["display"] == "ministry–sector, states"
    assert rows["Ongoing projects"]["june2024"]["value"] == 1810
    assert rows["Ongoing projects"]["oct2026"]["value"] == 1862


@needs_results
def test_not_yet_due_has_no_calendar_shortcut():
    """In the not-yet-due group no project is past its original month, so the deadline rule is undefined
    and the model must beat random ranking on its own."""
    ix = {r["label"].strip(): r["cells"] for r in paper.table_results()}
    assert ix["Deadline-passed rule, test AUC"]["oct2026_nyd"]["value"] is None
    captured, random_share = ix["Top 10% captures (random)"]["oct2026_nyd"]["value"]
    assert captured > random_share
    for s in ("june2024", "oct2026"):      # with past-deadline projects the rule is a strong baseline
        assert ix["Deadline-passed rule, test AUC"][s]["value"] > 0.8


def test_csv_getter_filters_and_sums(tmp_path, monkeypatch):
    import dataclasses
    import pandas as pd
    st = dataclasses.replace(common.STUDIES["oct2026"], results=tmp_path)
    monkeypatch.setitem(common.STUDIES, "tmp", st)
    pd.DataFrame({"ministry": ["A", "B", "B"], "sector": ["Rail & X", "Rail & X", "Road"], "n": [2, 288, 5]}) \
        .to_csv(tmp_path / "t.csv", index=False)
    assert paper.get("tmp", "t.csv:sector=Rail & X:n:sum") == 290
    assert paper.get("tmp", "t.csv:ministry=B;sector=Rail & X:n") == 288
    with pytest.raises(KeyError):
        paper.get("tmp", "t.csv:sector=Rail & X:n")     # two rows, not one
    (tmp_path / "j.json").write_text(json.dumps({"a": [{"b": 7}]}))
    assert paper.get("tmp", "j.json:a|0|b") == 7


@pytest.mark.skipif(not OCT_PDF.is_file(), reason="October 2026 PDF not present")
def test_october_edition_and_compilation_note_are_printed():
    import pdfplumber
    with pdfplumber.open(OCT_PDF) as pdf:
        first = pdf.pages[0].extract_text() or ""
        text = " ".join((pdf.pages[i].extract_text() or "") for i in range(min(6, len(pdf.pages))))
    assert "492" in first
    assert "PAIMANA portal" in text and "20th November 2026" in text
    assert common.STUDIES["oct2026"].edition == "492nd"
    assert common.STUDIES["oct2026"].compiled_from == "PAIMANA portal"


@needs_results
def test_paired_comparison_with_deadline_rule():
    """The paired bootstrap uses the same probabilities as the reported test AUC, and the difference is
    model minus rule on identical resamples."""
    for s in ("june2024", "oct2026"):
        snap = paper.get(s, "snapshot_check.json:model_vs_rule_paired")
        auc = paper.get(s, "test_metrics.json:ci|auc|estimate")
        rule = paper.get(s, "snapshot_check.json:rule_auc_test|estimate")
        assert abs(snap["model_auc_test"]["estimate"] - auc) < 1e-9
        d = snap["model_minus_rule_auc_test"]
        assert abs(d["estimate"] - (auc - rule)) < 1e-9
        assert d["ci_low"] <= d["estimate"] <= d["ci_high"]
    assert "note" in paper.get("oct2026_nyd", "snapshot_check.json:model_vs_rule_paired")   # rule undefined there


def test_provenance_note_matches_dataset():
    from bhoomiguard import config as C
    from bhoomiguard.data import dataset_sha256
    text = (C.PROJECT_ROOT / "Data" / "PROVENANCE.md").read_text(encoding="utf-8")
    assert dataset_sha256() in text and "synthetic" in text.lower()
    assert "Synthetic benchmark" in C.DATA_ORIGIN_NOTE
