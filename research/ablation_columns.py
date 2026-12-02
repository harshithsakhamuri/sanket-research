"""Plan-level violation columns for the recourse ablation (added to results/ablation_recourse.json)."""
from __future__ import annotations

import json

import pandas as pd

from .common import RESULTS

KEYS = ("identity_violation_rate", "direction_violation_rate", "immutable_violation_rate", "mean_features_changed")


def violation_columns(per: pd.DataFrame) -> dict[str, dict]:
    """Per-variant plan-level violation shares, computed from the per-project ablation table.

    identity:  pending != total - acquired, or land-pending % != recomputed % (plan as produced);
    direction: any actionable feature moved in its infeasible direction;
    immutable: district, stage, total parcels, total landowners or previous delay changed;
    features changed: all fields the plan changed (actionable + unlocked immutables).
    """
    out = {}
    for name, g in per.groupby("method", sort=False):
        out[name] = {
            "identity_violation_rate": float(g["raw_identity_violation"].astype(bool).mean()),
            "direction_violation_rate": float((g["direction_violations"] > 0).mean()),
            "immutable_violation_rate": float((g["immutable_violations"] > 0).mean()),
            "mean_features_changed": float(g["n_changed_all"].mean()),
        }
    return out


def add_violation_columns(path=None) -> dict:
    """Add the four violation columns to results/ablation_recourse.json (idempotent)."""
    jpath = path or RESULTS / "ablation_recourse.json"
    j = json.loads(jpath.read_text())
    cols = violation_columns(pd.read_csv(RESULTS / "ablation_recourse_per_project.csv"))
    for v in j["variants"]:
        v.update(cols[v["name"]])
    if "sampled" in j:
        sp = pd.read_csv(RESULTS / "ablation_recourse_sampled_per_project.csv")
        scols = violation_columns(sp)
        for v in j["sampled"]["variants"]:
            v.update(scols[v["name"]])
    jpath.write_text(json.dumps(j, indent=2))
    return j




def ensure() -> dict:
    """Return ablation_recourse.json, adding the violation columns first if they are missing."""
    j = json.loads((RESULTS / "ablation_recourse.json").read_text())
    if any(k not in v for v in j["variants"] for k in KEYS):
        j = add_violation_columns()
    return j
