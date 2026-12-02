"""Recourse ablation engine, bootstrap CIs, effort fairness and runtime helpers (real data)."""
import numpy as np
import pandas as pd
import pytest

from bhoomiguard import config as C
from bhoomiguard.data import features, target
from bhoomiguard.recourse import RecourseConfig, RecourseEngine
from research.bootstrap import bootstrap, interval, resample_indices
from research.exp_fairness import group_table, kruskal, magnitude
from research.exp_recourse_ablation import IMMUTABLE_NUMERIC, VARIANTS, AblatedEngine, Variant
from research.exp_runtime import cpu_name, machine

V = {v.name: v for v in VARIANTS}


@pytest.fixture(scope="module")
def bounds(parts):
    tr = parts["train"]
    return {f: (float(tr[f].min()), float(tr[f].max())) for f in C.NUMERIC}


def _abl(lr_model, mads, bounds, variant):
    return AblatedEngine(lambda X: lr_model.predict_proba(X[C.FEATURES])[:, 1], mads, bounds, variant)


@pytest.mark.parametrize("margin", [0.0, 0.05])
def test_full_variant_reproduces_production_engine(lr_model, mads, bounds, flagged_test, lr_threshold, margin):
    base = RecourseEngine(lambda X: lr_model.predict_proba(X[C.FEATURES])[:, 1], mads, RecourseConfig(margin=margin))
    abl = _abl(lr_model, mads, bounds, Variant("t", "t", margin=margin))
    for x in flagged_test[:8]:
        r0 = base.find(x, lr_threshold)
        r1 = abl.find(x, lr_threshold)
        assert r0.status == r1["status"]
        assert r1["cf"] == r0.counterfactual
        assert r1["effort_all"] == pytest.approx(r0.effort)


def test_no_tightening_never_cheaper(lr_model, mads, bounds, flagged_test, lr_threshold):
    full = _abl(lr_model, mads, bounds, V["full"])
    loose = _abl(lr_model, mads, bounds, V["no_tightening"])
    for x in flagged_test[:8]:
        a, b = full.find(x, lr_threshold), loose.find(x, lr_threshold)
        if a["status"] == b["status"] == "found":
            assert b["effort_all"] >= a["effort_all"] - 1e-9


def test_no_recompute_leaves_derived_stale_but_true_cf_is_consistent(lr_model, mads, bounds, flagged_test, lr_threshold):
    eng = _abl(lr_model, mads, bounds, V["no_recompute"])
    for x in flagged_test[:10]:
        r = eng.find(x, lr_threshold)
        cf, true = r["cf"], r["cf_true"]
        assert cf["pending_land_parcels"] == x["pending_land_parcels"]
        assert true["pending_land_parcels"] == true["total_land_parcels"] - true["acquired_land_parcels"]
        assert cf["land_pending_percent"] == x["land_pending_percent"]


def test_no_directions_stays_within_training_bounds(lr_model, mads, bounds, flagged_test, lr_threshold):
    eng = _abl(lr_model, mads, bounds, V["no_directions"])
    for x in flagged_test[:6]:
        pos, neg = eng.ranges(x)
        assert (neg >= 0).all() and (pos >= 0).all()
        cf = eng.find(x, lr_threshold)["cf_true"]
        for f in ("compensation_pending", "legal_cases", "documents_pending", "objections_count", "approval_pending_days"):
            assert 0 <= cf[f] <= max(bounds[f][1], x[f])
        assert 0 <= cf["survey_completed_percent"] <= 100
        assert 0 <= cf["acquired_land_parcels"] <= cf["total_land_parcels"]
        for f in C.IMMUTABLE:
            assert cf[f] == x[f]


def test_no_locks_keeps_categories_and_logical_bounds(lr_model, mads, bounds, flagged_test, lr_threshold):
    eng = _abl(lr_model, mads, bounds, V["no_locks"])
    assert set(IMMUTABLE_NUMERIC) <= set(eng.features)
    for x in flagged_test[:4]:
        cf = eng.find(x, lr_threshold)["cf_true"]
        assert cf["district"] == x["district"] and cf["current_stage"] == x["current_stage"]
        assert cf["acquired_land_parcels"] <= cf["total_land_parcels"]
        assert cf["compensation_pending"] <= cf["total_landowners"]
        assert 0 <= cf["previous_delay_days"] <= x["previous_delay_days"]


def test_bootstrap_is_seeded_and_brackets_estimate(parts):
    y = target(parts["test"]).astype(float)
    a = bootstrap(lambda i: y[i].mean(), len(y))
    b = bootstrap(lambda i: y[i].mean(), len(y))
    assert a == b
    assert a["ci_low"] < a["estimate"] < a["ci_high"]
    assert a["n_resamples"] == 1000
    assert resample_indices(50).shape == (1000, 50)
    small = bootstrap(lambda i: y[:200][i].mean(), 200)
    assert (small["ci_high"] - small["ci_low"]) > (a["ci_high"] - a["ci_low"])


def test_interval_ignores_nan_resamples():
    d = interval(0.5, np.array([0.4, np.nan, 0.6]))
    assert d["n_resamples"] == 2 and d["ci_low"] <= d["ci_high"]


def test_kruskal_effect_sizes_on_real_groups(parts):
    te = parts["test"]
    groups = {k: g["approval_pending_days"].to_numpy() for k, g in te.groupby("current_stage")}
    r = kruskal(groups)
    n, k = sum(len(g) for g in groups.values()), len(groups)
    assert r["epsilon_squared"] == pytest.approx(r["H"] / (n - 1))
    assert r["eta_squared_h"] == pytest.approx((r["H"] - k + 1) / (n - k))
    assert kruskal({"a": np.ones(5), "b": np.ones(4)})["H"] is None
    assert magnitude(0.001) == "negligible" and magnitude(0.2) == "large"


def test_group_table_flags_small_groups(df):
    te = df
    df = pd.DataFrame({"stage": te["current_stage"], "effort": te["legal_cases"].astype(float),
                       "valid": True, "n_changed": te["objections_count"] % 3})
    rows = {r["stage"]: r for r in group_table(df, "stage")}
    for s, r in rows.items():
        assert r["reliable"] == (r["n"] >= 30)
        assert r["median_effort"]["ci_low"] <= r["median_effort"]["estimate"] <= r["median_effort"]["ci_high"]
    assert any(not r["reliable"] for r in rows.values())  # Survey has 3 projects in the dataset


def test_machine_info():
    m = machine()
    assert cpu_name() and m["python"].count(".") == 2 and m["logical_cores"] >= 1
