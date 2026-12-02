"""Effort fairness: does the burden of the advice differ by district or stage?

For the production recourse plans ("ours", margin 0) on every flagged test
project: median effort, validity and number of actions per group with
bootstrap 95% CIs, Kruskal-Wallis tests (all groups and reliable groups only)
with epsilon-squared and eta-squared(H) effect sizes. Groups with fewer than
30 projects are flagged unreliable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from bhoomiguard import config as C

from .bootstrap import bootstrap
from .common import RESULTS, Context, save_csv, save_json

MIN_N = 30


def kruskal(groups: dict[str, np.ndarray]) -> dict:
    """Kruskal-Wallis H with epsilon^2 = H/(n-1) and eta^2_H = (H-k+1)/(n-k)."""
    arrs = [np.asarray(g, dtype=float) for g in groups.values() if len(g) > 0]
    n, k = sum(len(a) for a in arrs), len(arrs)
    if k < 2:
        return {"k": k, "n": n, "H": None, "p_value": None, "epsilon_squared": None, "eta_squared_h": None,
                "note": "fewer than two groups"}
    if len(np.unique(np.concatenate(arrs))) == 1:
        return {"k": k, "n": n, "H": None, "p_value": None, "epsilon_squared": None, "eta_squared_h": None,
                "note": "all values identical; test undefined"}
    h, p = st.kruskal(*arrs)
    return {"k": k, "n": n, "H": float(h), "p_value": float(p), "epsilon_squared": float(h / (n - 1)),
            "eta_squared_h": float((h - k + 1) / (n - k)) if n > k else None, "note": ""}


def magnitude(eps2: float | None) -> str | None:
    """Conventional labels for epsilon^2 (Rea & Parker style cut-offs)."""
    if eps2 is None:
        return None
    return "negligible" if eps2 < 0.01 else "small" if eps2 < 0.04 else "moderate" if eps2 < 0.16 else "large"


def group_table(df: pd.DataFrame, by: str) -> list[dict]:
    rows = []
    for key, g in df.groupby(by, sort=True):
        e, v, a = g.effort.to_numpy(float), g.valid.to_numpy(float), g.n_changed.to_numpy(float)
        rows.append({
            by: str(key), "n": int(len(g)), "reliable": bool(len(g) >= MIN_N),
            "median_effort": bootstrap(lambda i: float(np.median(e[i])), len(g)),
            "validity": bootstrap(lambda i: float(v[i].mean()), len(g)),
            "mean_actions": bootstrap(lambda i: float(a[i].mean()), len(g)),
            "median_actions": float(np.median(a)),
        })
    return rows


def tests(df: pd.DataFrame, by: str, rows: list[dict]) -> dict:
    reliable = {r[by] for r in rows if r["reliable"]}
    out = {}
    for col in ("effort", "n_changed"):
        allg = {k: g[col].to_numpy() for k, g in df.groupby(by)}
        relg = {k: v for k, v in allg.items() if k in reliable}
        a, r = kruskal(allg), kruskal(relg)
        a["magnitude"], r["magnitude"] = magnitude(a["epsilon_squared"]), magnitude(r["epsilon_squared"])
        out[col] = {"all_groups": a, "reliable_groups_only": r}
    if df.valid.nunique() > 1:
        ct = pd.crosstab(df[by], df.valid)
        chi2, p, dof, _ = st.chi2_contingency(ct.to_numpy(), correction=False)
        out["validity"] = {"test": "chi-square", "chi2": float(chi2), "p_value": float(p), "dof": int(dof)}
    else:
        out["validity"] = {"test": None, "note": f"validity is constant ({df.valid.iloc[0]}) across all projects"}
    return out


def run(ctx: Context) -> None:
    df = pd.read_csv(RESULTS / "advice_ours.csv")
    df["valid"] = df["valid"].astype(bool)
    res = {"method": "ours (constraint-aware recourse, margin 0)", "n_projects": int(len(df)),
           "min_n_reliable": MIN_N, "n_resamples": 1000, "seed": C.SEED}
    flat = []
    for by in ("district", "stage"):
        rows = group_table(df, by)
        res[by] = {"groups": rows, "tests": tests(df, by, rows),
                   "unreliable_groups": [r[by] for r in rows if not r["reliable"]]}
        for r in rows:
            flat.append({"by": by, "group": r[by], "n": r["n"], "reliable": r["reliable"],
                         **{f"{m}_{k}": r[m][k] for m in ("median_effort", "validity", "mean_actions")
                            for k in ("estimate", "ci_low", "ci_high")}, "median_actions": r["median_actions"]})
    save_csv("effort_fairness.csv", pd.DataFrame(flat))
    save_json("effort_fairness.json", res)
