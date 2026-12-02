"""Monotone constraints, calibration bounds, conformal coverage, fix-first budgets."""
import numpy as np
import pandas as pd
import pytest

from bhoomiguard import config as C
from bhoomiguard import prioritise
from bhoomiguard.conformal import MondrianConformal, SplitConformal
from bhoomiguard.data import features, recompute_derived, target
from bhoomiguard.metrics import ece
from bhoomiguard.models import make_pipeline
from bhoomiguard.recourse import RecourseEngine


@pytest.fixture(scope="module")
def mono(parts):
    return make_pipeline("lgbm_mono").fit(features(parts["train"]), target(parts["train"]))


def test_monotone_constraints_respected_on_each_feature(mono, parts):
    X = features(parts["test"]).iloc[:300].reset_index(drop=True)
    base = mono.predict_proba(X)[:, 1]
    for f, sign in C.MONOTONE.items():
        if f in C.DERIVED:
            continue
        for step in (1, 5, 25):
            Xn = X.copy()
            if f == "survey_completed_percent":
                Xn[f] = np.minimum(100.0, Xn[f] + step)
            elif f == "acquired_land_parcels":
                Xn[f] = np.minimum(Xn["total_land_parcels"], Xn[f] + step)
            else:
                Xn[f] = Xn[f] + step
            Xn = recompute_derived(Xn)[C.FEATURES]
            new = mono.predict_proba(Xn)[:, 1]
            if sign > 0:
                assert (new >= base - 1e-12).all(), f
            else:
                assert (new <= base + 1e-12).all(), f


def test_feasible_actions_never_raise_monotone_risk(mono, parts, mads):
    eng = RecourseEngine(lambda Z: mono.predict_proba(Z[C.FEATURES])[:, 1], mads)
    X = features(parts["test"]).iloc[:60]
    for x in X.to_dict(orient="records"):
        rng = eng.feasible_range(x)
        base = eng.predict_fn(eng.build(x, np.zeros((1, 7))))[0]
        d = np.diag(rng) * 0.5
        risks = eng.predict_fn(eng.build(x, eng.round_deltas(d, rng)))
        assert (risks <= base + 1e-12).all()


def test_calibrated_probabilities_bounded_and_calibrated(parts, lr_model):
    p = lr_model.predict_proba(features(parts["test"]))[:, 1]
    assert np.all((p >= 0) & (p <= 1))
    assert ece(target(parts["test"]), p) < 0.05


def test_calibration_method_selected_by_cv_brier(parts):
    from bhoomiguard.calibration import select_method
    sub = parts["train"].iloc[:2500]
    res = select_method("lr", features(sub), target(sub), n_jobs=1)
    briers = {m: res["cv_metrics"][m]["brier"] for m in ("sigmoid", "isotonic")}
    assert res["chosen"] == min(briers, key=briers.get)


def test_conformal_coverage_on_held_out(parts, lr_model):
    pv = lr_model.predict_proba(features(parts["val"]))[:, 1]
    pt = lr_model.predict_proba(features(parts["test"]))[:, 1]
    cp = SplitConformal.fit(pv, target(parts["val"]), 0.10)
    ev = cp.evaluate(pt, target(parts["test"]))
    assert ev["coverage"] >= 0.88  # 0.90 target; n=2000 gives s.e. ~0.007
    assert 1.0 <= ev["mean_set_size"] <= 2.0
    labels = cp.labels(pt)
    assert set(labels) <= {"delay", "no delay", "uncertain"}


def test_conformal_labels_follow_sets():
    cp = SplitConformal(alpha=0.1, qhat=0.7, n_calibration=100)
    assert cp.labels(np.array([0.95, 0.05, 0.5])) == ["delay", "no delay", "uncertain"]


def _items(parts, lr_model, lr_threshold, mads):
    eng = RecourseEngine(lambda Z: lr_model.predict_proba(Z[C.FEATURES])[:, 1], mads)
    X = features(parts["test"])
    p = lr_model.predict_proba(X)[:, 1]
    out = []
    for i in np.flatnonzero(p >= lr_threshold)[:40]:
        r = eng.find(X.iloc[i].to_dict(), lr_threshold)
        out.append(prioritise.Item(str(i), r.original_risk, r.new_risk, r.effort, r.valid))
    return out


def test_fix_first_never_exceeds_budget(parts, lr_model, lr_threshold, mads):
    items = _items(parts, lr_model, lr_threshold, mads)
    total = sum(i.effort for i in items)
    for cap in (1, 3, 10, 25, 100):
        for budget in (None, 0.0, total * 0.1, total * 0.5, total):
            for strat in prioritise.STRATEGIES:
                s = prioritise.select(items, cap, budget, strat)
                assert s["n_selected"] <= cap
                if budget is not None:
                    assert s["effort_used"] <= budget + 1e-9


def test_fix_first_orders_by_gain_per_effort(parts, lr_model, lr_threshold, mads):
    items = _items(parts, lr_model, lr_threshold, mads)
    ranked = prioritise.order(items, "fix_first")
    ratios = [i.gain / i.effort for i in ranked]
    assert all(a >= b - 1e-12 for a, b in zip(ratios, ratios[1:]))
    risk = [i.risk for i in prioritise.order(items, "risk_only")]
    assert risk == sorted(risk, reverse=True)


def test_prioritise_rejects_negative_budget():
    with pytest.raises(ValueError):
        prioritise.select([], -1)


def test_mondrian_conformal_class_conditional_coverage():
    """Mondrian sets reach 1 - alpha coverage within each true class on exchangeable data."""
    rng = np.random.default_rng(0)
    n = 20000
    y = (rng.random(n) < 0.3).astype(int)
    p = np.clip(np.where(y == 1, rng.beta(4, 3, n), rng.beta(2, 5, n)), 0, 1)
    cal, te = slice(0, n // 2), slice(n // 2, n)
    cp = MondrianConformal.fit(p[cal], y[cal], 0.10)
    has0, has1 = cp.sets(p[te])
    cov = np.where(y[te] == 1, has1, has0)
    for k in (0, 1):
        assert cov[y[te] == k].mean() >= 0.88
    ev = cp.evaluate(p[te], y[te])
    assert {"qhat_no_delay", "qhat_delay", "coverage_delayed", "coverage_not_delayed"} <= set(ev)
    assert set(cp.labels(np.array([0.01, 0.5, 0.99]))) <= {"delay", "no delay", "uncertain"}
    with pytest.raises(ValueError):
        MondrianConformal.fit(np.array([0.2, 0.9]), np.array([0, 0]), 0.1)

