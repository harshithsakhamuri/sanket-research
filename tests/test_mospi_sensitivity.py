"""Sensitivity analyses on the official MoSPI reports (paper v7, Section V):

* the June 2024 list labelled with the October 2026 rule (research/mospi/dataset_june2024_unified.py);
* elapsed-time baselines on the not-yet-due test projects (research/mospi/experiments.py:elapsed_baseline);
* the candidate-pool check: decision tree and SVC added on the same CV folds (experiments.py:pool_check).

Label and scoring tests need only the extracted CSVs; result tests skip when the studies have not been run.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from research.mospi import common, compare, experiments

JUNE_CSV = common.STUDIES["june2024"].csv_path
OCT_CSV = common.STUDIES["oct2026"].csv_path
needs_june = pytest.mark.skipif(not JUNE_CSV.is_file(), reason="June 2024 CSV not present")


@pytest.fixture
def study():
    prev = common.current().name

    def _use(name):
        common.use(name)
        return common.dataset()
    yield _use
    common.use(prev)


@needs_june
def test_unified_label_changes_only_past_deadline_projects(study):
    J = study("june2024")
    june = J.modelling_frame(J.load())
    U = study("june2024_unified")
    uni = U.modelling_frame(U.load())
    assert len(uni) == len(june)
    assert (uni["serial_no"].to_numpy() == june["serial_no"].to_numpy()).all()
    changed = uni["delayed"].to_numpy() != june["delayed"].to_numpy()
    due = uni["due_by_report_date"].astype(bool).to_numpy()
    assert changed.sum() > 0
    assert not (changed & ~due).any()                  # not-yet-due labels are identical
    # every change is June label 0 -> 1 for a past-deadline project whose anticipated month already passed
    assert (june["delayed"].to_numpy()[changed] == 0).all() and (uni["delayed"].to_numpy()[changed] == 1).all()
    assert (uni.loc[changed, "anticipated_completion"] < U.REPORT_MONTH).all()
    # under the October rule a project past its original month is never on time
    passed = (uni["original_completion"] < U.REPORT_MONTH).to_numpy()
    assert (uni["delayed"].to_numpy()[passed] == 1).all()


@needs_june
def test_unified_label_columns_are_forbidden_features(study):
    U = study("june2024_unified")
    m = U.modelling_frame(U.load())
    for col in ("expected_completion", "effective_completion", "june_rule_delayed", "anticipated_completion",
                "time_overrun_months", "delayed", "due_by_report_date"):
        with pytest.raises(ValueError):
            U.features(m, U.SANCTION_FEATURES + [col])
    assert list(U.features(m, U.SANCTION_FEATURES).columns) == U.SANCTION_FEATURES


def test_elapsed_scores_use_only_calendar_fields(study):
    study("oct2026")                                   # report month 2026-10
    m = pd.DataFrame({"date_of_approval": ["2024-10", "2026-04", None, "2025-10"],
                      "planned_duration_months": [48.0, 12.0, 30.0, 0.0]})
    s = experiments.elapsed_scores(m)
    assert s["elapsed_months"][:2].tolist() == [24.0, 6.0]
    assert np.isnan(s["elapsed_months"][2]) and s["elapsed_months"][3] == 12.0
    assert s["elapsed_share"][:2].tolist() == [0.5, 0.5]
    assert np.isnan(s["elapsed_share"][2]) and np.isnan(s["elapsed_share"][3])   # missing / non-positive plan


def test_capture_ties_shares_tied_projects():
    y = np.array([1, 0, 1, 0, 0])
    assert experiments.capture_ties(y, np.array([5.0, 4, 3, 2, 1]), 2) == 0.5
    # three projects tied at the top, two of them delayed: the top 2 capture 2 * 2/3 of the 2 delayed
    assert experiments.capture_ties(y, np.array([1.0, 1, 1, 0, 0]), 2) == pytest.approx(2 / 3)
    assert np.isnan(experiments.capture_ties(np.zeros(3), np.arange(3.0), 1))


ELAPSED = ("june2024", "oct2026", "oct2026_nyd", "june2024_unified")


def _have(st: str) -> bool:
    return (common.STUDIES[st].results / "elapsed_baseline.json").is_file()


@pytest.mark.parametrize("name", ELAPSED)
def test_elapsed_baseline_uses_snapshot_test_projects(name):
    if not _have(name):
        pytest.skip(f"{name} not run")
    base = common.STUDIES[name].results
    e = json.loads((base / "elapsed_baseline.json").read_text(encoding="utf-8"))
    g = json.loads((base / "snapshot_check.json").read_text(encoding="utf-8"))["model_auc_test_by_group"]["not_yet_due"]
    assert (e["n_test"], e["n_delayed_test"]) == (g["n"], g["delayed"])
    assert e["results"]["model"]["auc"] == g["auc"]   # same projects, same resamples
    for b in experiments.ELAPSED_BASELINES:
        r = e["results"][b]
        assert r["sign"] in (1.0, -1.0) and (r["sign"] > 0) == (r["train_auc"] >= 0.5)
        d = r["model_minus_baseline_auc"]
        assert d["estimate"] == pytest.approx(e["results"]["model"]["auc"]["estimate"] - r["auc"]["estimate"])


@pytest.mark.skipif(not OCT_CSV.is_file(), reason="October 2026 CSV not present")
def test_elapsed_baseline_fits_on_training_split_only(study):
    if not _have("oct2026_nyd"):
        pytest.skip("oct2026_nyd not run")
    D = study("oct2026_nyd")
    m = D.modelling_frame(D.load())
    y = D.target(m)
    tr, va, te = experiments.split(y)
    e = json.loads((common.results_dir() / "elapsed_baseline.json").read_text(encoding="utf-8"))
    for b, s in experiments.elapsed_scores(m).items():
        r = e["results"][b]
        assert r["fill_value_train_median"] == pytest.approx(float(np.nanmedian(s[tr])))
        filled = np.where(np.isnan(s), r["fill_value_train_median"], s)
        assert r["train_auc"] == pytest.approx(roc_auc_score(y[tr], filled[tr]))
        # the reported test AUC follows from the training-split sign alone
        assert r["auc"]["estimate"] == pytest.approx(roc_auc_score(y[te], r["sign"] * filled[te]))


@pytest.mark.skipif(not (JUNE_CSV.is_file() and OCT_CSV.is_file()), reason="extracted CSVs not present")
def test_linkage_diagnostic_matches_saved_comparison():
    saved = common.STUDIES["oct2026"].results / "comparison_with_june2024.json"
    if not saved.is_file():
        pytest.skip("comparison not built")
    link = json.loads(saved.read_text(encoding="utf-8"))["cross_edition_linkage"]
    assert link == compare.linkage_diagnostic()
    assert link["oct_codes_matching_june_ids"] == 0
    assert link["name_matches_same_cost_completion_and_approval"] <= link["exact_name_matches"]


def test_pool_extra_completes_the_synthetic_pool():
    """Official pool + extras = the synthetic benchmark's ten candidates minus stage-only LR."""
    from bhoomiguard.models import MODEL_LABELS
    assert set(experiments.MODELS) | set(experiments.POOL_EXTRA) == set(MODEL_LABELS) - {"stage_lr", "lgbm_mono"}
    assert not set(experiments.MODELS) & set(experiments.POOL_EXTRA)


@pytest.mark.parametrize("name", ELAPSED)
def test_pool_check_reuses_reported_cv(name):
    base = common.STUDIES[name].results
    if not (base / "cv_sanction_pool_check.json").is_file():
        pytest.skip(f"{name} pool check not run")
    pc = json.loads((base / "cv_sanction_pool_check.json").read_text(encoding="utf-8"))
    cv = json.loads((base / "cv_sanction.json").read_text(encoding="utf-8"))
    assert pc["selected_model_reported"] == cv["selected_model"]
    for r in cv["summary"]:
        assert pc["cv_auc"][r["model"]]["mean"] == pytest.approx(r["auc_mean"], abs=1e-12)
    ranked = sorted((m for m in pc["cv_auc"] if m != "majority"), key=lambda m: -pc["cv_auc"][m]["mean"])
    assert pc["selected_model_full_pool"] == ranked[0]
    assert pc["selection_unchanged"] == (ranked[0] == cv["selected_model"])
