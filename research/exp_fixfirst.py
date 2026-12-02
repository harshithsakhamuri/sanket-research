"""E7 - fix-first prioritisation vs risk-only ranking under officer capacity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from bhoomiguard import config as C
from bhoomiguard.prioritise import Item, curve, select

from .common import Context, RESULTS, save_csv, save_json

CAPACITIES = [10, 25, 50, 100, 200, 400]
N_RANDOM = 200


def run(ctx: Context) -> None:
    ours = pd.read_csv(RESULTS / "advice_ours.csv")
    items = [Item(id=str(r.project_id), risk=float(r.risk), new_risk=float(r.new_risk),
                  effort=float(r.effort), valid=bool(r.valid)) for r in ours.itertuples()]
    curves = []
    for strat in ("fix_first", "risk_only", "gain_only"):
        for row in curve(items, strat):
            curves.append({"strategy": strat, **row})
    rng = np.random.default_rng(C.SEED)
    eligible = [it for it in items if it.gain > 0]
    gains = np.array([it.gain for it in eligible])
    efforts = np.array([it.effort for it in eligible])
    rand_g = np.zeros(len(eligible))
    rand_e = np.zeros(len(eligible))
    for _ in range(N_RANDOM):
        perm = rng.permutation(len(eligible))
        rand_g += np.cumsum(gains[perm])
        rand_e += np.cumsum(efforts[perm])
    for k in range(len(eligible)):
        curves.append({"strategy": "random_mean", "capacity": k + 1,
                       "expected_delays_averted": rand_g[k] / N_RANDOM, "effort_used": rand_e[k] / N_RANDOM})
    cdf = pd.DataFrame(curves)
    save_csv("fixfirst_curve.csv", cdf)

    at_n = []
    for n in CAPACITIES:
        if n > len(eligible):
            continue
        rec = {"capacity": n}
        for strat in ("fix_first", "risk_only", "gain_only"):
            s = select(items, n, None, strat)
            rec[f"{strat}_averted"] = s["expected_delays_averted"]
            rec[f"{strat}_effort"] = s["effort_used"]
            rec[f"{strat}_below_threshold"] = s["projects_below_threshold"]
        r = cdf[(cdf.strategy == "random_mean") & (cdf.capacity == n)].iloc[0]
        rec["random_averted"] = float(r.expected_delays_averted)
        rec["random_effort"] = float(r.effort_used)
        rec["fix_first_averted_per_effort"] = rec["fix_first_averted"] / rec["fix_first_effort"]
        rec["risk_only_averted_per_effort"] = rec["risk_only_averted"] / rec["risk_only_effort"]
        at_n.append(rec)
    save_csv("fixfirst_at_capacity.csv", pd.DataFrame(at_n))

    total_effort = float(efforts.sum())
    budgets = [round(total_effort * f, 3) for f in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)]
    eb = []
    for E in budgets:
        rec = {"effort_budget": E, "budget_share_of_total": E / total_effort}
        for strat in ("fix_first", "risk_only"):
            s = select(items, len(items), E, strat)
            rec[f"{strat}_averted"] = s["expected_delays_averted"]
            rec[f"{strat}_n_projects"] = s["n_selected"]
            rec[f"{strat}_effort_used"] = s["effort_used"]
            assert s["effort_used"] <= E + 1e-9
        eb.append(rec)
    save_csv("fixfirst_effort_budget.csv", pd.DataFrame(eb))
    save_json("fixfirst.json", {
        "n_flagged": len(items), "n_with_positive_gain": len(eligible),
        "total_effort_all_plans": total_effort,
        "total_expected_delays_averted_all_plans": float(gains.sum()),
        "at_capacity": at_n, "effort_budget": eb,
        "note": "Expected delays averted are model-estimated sums of risk reductions, not observed outcomes.",
    })
