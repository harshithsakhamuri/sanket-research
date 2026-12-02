"""Recourse: immutables untouched, feasible directions, identities, validity, effort."""
import numpy as np
import pandas as pd
import pytest

from bhoomiguard import config as C
from bhoomiguard import rules
from bhoomiguard.recourse import ACTION_FEATURES, RecourseConfig, RecourseEngine


@pytest.fixture(scope="module")
def engine(lr_model, mads):
    return RecourseEngine(lambda X: lr_model.predict_proba(X[C.FEATURES])[:, 1], mads, RecourseConfig())


@pytest.fixture(scope="module")
def results(engine, flagged_test, lr_threshold):
    return [(x, engine.find(x, lr_threshold)) for x in flagged_test]


def test_immutables_untouched(results):
    for x, r in results:
        for f in C.IMMUTABLE:
            assert r.counterfactual[f] == x[f], f


def test_feasible_directions_and_bounds(results):
    for x, r in results:
        cf = r.counterfactual
        for f, d in C.ACTIONABLE.items():
            delta = (cf[f] - x[f]) * d
            assert delta >= -1e-9, f"{f} moved in an infeasible direction"
        assert 0 <= cf["acquired_land_parcels"] <= cf["total_land_parcels"]
        assert 0 <= cf["survey_completed_percent"] <= 100
        for f in ("compensation_pending", "legal_cases", "documents_pending", "objections_count", "approval_pending_days"):
            assert cf[f] >= 0


def test_derived_identities_hold(results):
    for _, r in results:
        cf = r.counterfactual
        pending = cf["total_land_parcels"] - cf["acquired_land_parcels"]
        assert cf["pending_land_parcels"] == pending
        assert abs(cf["land_pending_percent"] - round(pending / cf["total_land_parcels"] * 100, 2)) < 1e-9


def test_validity_matches_model(results, lr_model, lr_threshold):
    n_found = 0
    for _, r in results:
        p = lr_model.predict_proba(pd.DataFrame([r.counterfactual])[C.FEATURES])[:, 1][0]
        assert abs(p - r.new_risk) < 1e-9
        if r.status == "found":
            n_found += 1
            assert r.valid and p < lr_threshold
        else:
            assert r.status == "infeasible" and not r.valid
    assert n_found > 0


def test_effort_is_mad_scaled_l1(results, mads):
    for x, r in results:
        expected = sum(abs(r.counterfactual[f] - x[f]) / mads[f] for f in ACTION_FEATURES)
        assert r.effort == pytest.approx(expected, rel=1e-9, abs=1e-9)
        assert r.n_changed == sum(abs(r.counterfactual[f] - x[f]) > 1e-9 for f in ACTION_FEATURES)


def test_tightening_is_minimal_per_feature(engine, results, lr_threshold):
    """No single changed feature can be reduced by one unit and stay valid."""
    for x, r in results[:10]:
        if r.status != "found":
            continue
        for a in r.actions:
            j = ACTION_FEATURES.index(a.feature)
            unit = 0.1 if a.feature == "survey_completed_percent" else 1.0
            d = np.array([C.ACTIONABLE[f] * (r.counterfactual[f] - x[f]) for f in ACTION_FEATURES], dtype=float)
            d[j] = max(0.0, d[j] - unit)
            risk = engine.predict_fn(engine.build(x, d[None, :]))[0]
            assert risk >= lr_threshold - 1e-12


def test_safety_margin_respected(engine, flagged_test, lr_threshold):
    for x in flagged_test[:10]:
        r = engine.find(x, lr_threshold, margin=0.05)
        if r.status == "found":
            assert r.new_risk < lr_threshold - 0.05


def test_not_flagged_needs_no_action(engine, parts, lr_model, lr_threshold):
    from bhoomiguard.data import features
    X = features(parts["test"])
    p = lr_model.predict_proba(X)[:, 1]
    i = int(np.argmin(p))
    r = engine.find(X.iloc[i].to_dict(), lr_threshold)
    assert r.status == "not_flagged" and r.n_changed == 0 and r.effort == 0


def test_infeasible_reported_not_hidden(engine, flagged_test):
    r = engine.find(flagged_test[0], threshold=1e-6)
    assert r.status == "infeasible" and r.valid is False


def test_rule_minimum_stops_actionable_rules(parts, flagged_test):
    thr = rules.fit_thresholds(parts["train"])
    for x in flagged_test:
        after = rules.rule_minimum(x, thr)
        remaining = set(rules.fired(after, thr))
        assert remaining <= {"previous_delay_days"}
        for f in C.IMMUTABLE:
            assert after[f] == x[f]
