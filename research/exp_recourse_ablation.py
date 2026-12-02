"""Recourse ablation: remove one component of the method at a time.

Full method = constraint-aware recourse with safety margin 0.05 (the
robustness-oriented configuration). Variants remove, in turn:

(a) greedy tightening     - keep the cheapest valid grid point as is;
(b) the safety margin     - target ``risk < threshold`` instead of ``< threshold - 0.05``;
(c) derived recomputation - pending parcels / land-pending % keep their old values
                            while acquired parcels change (the plan is then scored on
                            the TRUE project, where the derived fields do change);
(d) feasible directions   - every actionable field may also move the "wrong" way,
                            within the observed training range (level -1 = full reverse range);
(e) immutable locks       - total parcels, total landowners and previous delay may
                            also be reduced (searched at {0, 1} of their range, then
                            refined by the same tightening); district and stage stay fixed.

With every component on, :class:`AblatedEngine` reproduces
:class:`bhoomiguard.recourse.RecourseEngine` exactly (tested).
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from bhoomiguard import config as C
from bhoomiguard.data import features, recompute_derived, target
from bhoomiguard.recourse import ACTION_FEATURES
from bhoomiguard.stats import wilcoxon_paired

from .common import Context, save_csv, save_json
from .ablation_columns import add_violation_columns
from .exp_advice import Plausibility, alternative_models, evaluate, flagged_test

log = logging.getLogger(__name__)
IMMUTABLE_NUMERIC = ["total_land_parcels", "total_landowners", "previous_delay_days"]
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
REVERSE_LEVEL = -1.0
IMMUTABLE_LEVELS = (0.0, 1.0)
FULL_MARGIN = 0.05


@dataclass(frozen=True)
class Variant:
    name: str
    label: str
    tighten: bool = True
    margin: float = FULL_MARGIN
    recompute: bool = True
    feasible: bool = True
    lock: bool = True


VARIANTS = [
    Variant("full", "Full method (margin 0.05)"),
    Variant("no_tightening", "(a) No greedy tightening", tighten=False),
    Variant("no_margin", "(b) No safety margin", margin=0.0),
    Variant("no_recompute", "(c) No derived recomputation", recompute=False),
    Variant("no_directions", "(d) No feasible directions", feasible=False),
    Variant("no_locks", "(e) No immutable locks", lock=False),
]


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


class AblatedEngine:
    """Recourse search with switchable components (research use only)."""

    def __init__(self, predict_fn, mad: dict, bounds: dict, variant: Variant, fine_steps: int = 50,
                 max_steps: int = 30, chunk: int = 200_000):
        self.predict_fn, self.v = predict_fn, variant
        self.features = list(ACTION_FEATURES) + ([] if variant.lock else IMMUTABLE_NUMERIC)
        self.dirs = np.array([C.ACTIONABLE.get(f, -1) for f in self.features], dtype=float)
        self.is_int = np.array([f in C.INTEGER_COLUMNS for f in self.features])
        self.mad = np.array([float(mad[f]) for f in self.features])
        self.bounds, self.fine_steps, self.max_steps, self.chunk = bounds, fine_steps, max_steps, chunk

    def ranges(self, x: dict) -> tuple[np.ndarray, np.ndarray]:
        """Largest move in the feasible direction (pos) and in the reverse direction (neg)."""
        pos = np.zeros(len(self.features))
        neg = np.zeros(len(self.features))
        for j, f in enumerate(self.features):
            v = float(x[f])
            hi = float(self.bounds[f][1])
            if f == "acquired_land_parcels":
                pos[j], neg[j] = x["total_land_parcels"] - x["acquired_land_parcels"], v
            elif f == "survey_completed_percent":
                pos[j], neg[j] = round(C.SURVEY_MAX - v, 1), v
            elif f == "total_land_parcels":
                pos[j], neg[j] = v - x["acquired_land_parcels"], hi - v
            elif f == "total_landowners":
                pos[j], neg[j] = v - x["compensation_pending"], hi - v
            else:  # backlog-type actionable fields and previous delay: decrease to 0
                pos[j], neg[j] = v, hi - v
        pos, neg = np.clip(pos, 0, None), np.clip(neg, 0, None)
        if self.v.feasible:
            neg[:] = 0
        return pos, neg

    def _round(self, d: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
        out = np.where(self.is_int, np.round(d), np.round(d, 1))
        return np.clip(out, -neg, pos)

    def build(self, x: dict, D: np.ndarray) -> pd.DataFrame:
        m = D.shape[0]
        cols = {f: np.repeat(np.array([x[f]], dtype=object if f in C.CATEGORICAL else float), m) for f in C.FEATURES}
        for j, f in enumerate(self.features):
            cols[f] = float(x[f]) + self.dirs[j] * D[:, j]
        cols["survey_completed_percent"] = np.clip(np.round(cols["survey_completed_percent"], 1), 0, C.SURVEY_MAX)
        cols["acquired_land_parcels"] = np.minimum(cols["acquired_land_parcels"], cols["total_land_parcels"])
        if self.v.recompute:
            total = cols["total_land_parcels"]
            pending = np.clip(total - cols["acquired_land_parcels"], 0, None)
            cols["pending_land_parcels"] = pending
            cols["land_pending_percent"] = np.where(total > 0, np.round(pending / total * 100.0, 2), 0.0)
        df = pd.DataFrame(cols)[C.FEATURES]
        for f in C.INTEGER_COLUMNS:
            df[f] = np.round(df[f].astype(float)).astype(np.int64)
        for f in C.CATEGORICAL:
            df[f] = df[f].astype(str)
        return df

    def effort(self, D: np.ndarray) -> np.ndarray:
        return np.abs(np.atleast_2d(D)) @ (1.0 / self.mad)

    def predict(self, x: dict, D: np.ndarray) -> np.ndarray:
        return np.concatenate([self.predict_fn(self.build(x, D[i:i + self.chunk]))
                               for i in range(0, len(D), self.chunk)])

    def grid(self, x: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos, neg = self.ranges(x)
        per_dim = []
        for j, f in enumerate(self.features):
            lv = list(LEVELS if f in C.ACTIONABLE else IMMUTABLE_LEVELS)
            if neg[j] > 0:
                lv = [REVERSE_LEVEL] + lv
            vals = [lvl * (pos[j] if lvl >= 0 else neg[j]) for lvl in lv] if (pos[j] > 0 or neg[j] > 0) else [0.0]
            per_dim.append(sorted(set(vals)))
        D = np.array(list(itertools.product(*per_dim)), dtype=float)
        return np.unique(self._round(D, pos, neg), axis=0), pos, neg

    def _smaller(self, j: int, dj: float) -> np.ndarray:
        sign, m = np.sign(dj), abs(dj)
        unit = 1.0 if self.is_int[j] else 0.1
        vals = np.concatenate([np.linspace(0, m, self.fine_steps + 1), m - unit * np.arange(1, self.fine_steps + 1)])
        vals = np.round(vals) if self.is_int[j] else np.round(vals, 1)
        return sign * np.unique(vals[(vals >= 0) & (vals < m - 1e-9)])

    def _tighten(self, x: dict, d: np.ndarray, target: float) -> np.ndarray:
        d = d.copy()
        for _ in range(self.max_steps):
            rows = []
            for j in np.flatnonzero(d != 0):
                for val in self._smaller(j, d[j]):
                    cand = d.copy()
                    cand[j] = val
                    rows.append(cand)
            if not rows:
                break
            cands = np.array(rows)
            ok = self.predict(x, cands) < target
            if not ok.any():
                break
            cost = self.effort(cands)
            best = int(np.flatnonzero(ok)[np.argmin(cost[ok])])
            if cost[best] >= float(self.effort(d)[0]) - 1e-12:
                break
            d = cands[best]
        return d

    def find(self, x: dict, threshold: float) -> dict:
        x = {f: _py(x[f]) for f in C.FEATURES}
        target = threshold - self.v.margin
        zero = np.zeros((1, len(self.features)))
        risk0 = float(self.predict(x, zero)[0])
        if risk0 < threshold:
            d, status = zero[0], "not_flagged"
        else:
            D, _, _ = self.grid(x)
            risks = self.predict(x, D)
            valid = risks < target
            if not valid.any():
                d, status = D[int(np.argmin(risks))], "infeasible"
            else:
                cost = self.effort(D)
                n_changed = (D != 0).sum(axis=1)
                idx = np.flatnonzero(valid)
                d = D[idx[np.lexsort((risks[idx], n_changed[idx], cost[idx]))[0]]]
                if self.v.tighten:
                    d = self._tighten(x, d, target)
                status = "found"
        cf = self.build(x, d[None, :])
        claimed = float(self.predict_fn(cf)[0])
        cf_true = recompute_derived(cf)
        for f in C.INTEGER_COLUMNS:
            cf_true[f] = cf_true[f].astype(np.int64)
        return {"status": status, "original_risk": risk0, "claimed_risk": claimed,
                "claimed_valid": bool(claimed < target), "effort_all": float(self.effort(d)[0]),
                "n_changed_all": int((d != 0).sum()),
                "cf": {k: _py(v) for k, v in cf.iloc[0].to_dict().items()},
                "cf_true": {k: _py(v) for k, v in cf_true.iloc[0].to_dict().items()}}


def _worker(model, mad, bounds, variant, items, threshold):
    eng = AblatedEngine(lambda X: model.predict_proba(X[C.FEATURES])[:, 1], mad, bounds, variant)
    out = []
    for pid, x in items:
        t0 = time.perf_counter()
        r = eng.find(x, threshold)
        r["seconds"] = time.perf_counter() - t0
        out.append((pid, r))
    return out


def run_variant(model, mad, bounds, variant, ids, records, threshold, n_jobs=-1, chunk=20) -> list[dict]:
    items = list(zip(ids, records))
    parts = Parallel(n_jobs=n_jobs)(delayed(_worker)(model, mad, bounds, variant, items[i:i + chunk], threshold)
                                    for i in range(0, len(items), chunk))
    res = dict(p for part in parts for p in part)
    return [res[i] for i in ids]


def evaluate_variants(ctx: Context, variants: list[Variant], subset: np.ndarray | None = None):
    """Run and score ``variants`` on the flagged test projects (optionally a subset of them)."""
    b, t = ctx.bundle, ctx.threshold
    Xtr, ytr = features(ctx.train), target(ctx.train)
    Xf, ids, stages, records, risk0 = flagged_test(ctx)
    if subset is not None:
        ids = [ids[i] for i in subset]
        stages = [stages[i] for i in subset]
        records = [records[i] for i in subset]
        risk0 = risk0[subset]
    bounds = {f: (r["min"], r["max"]) for f, r in b.c["feature_ranges"].items()}
    alt = alternative_models(b, Xtr, ytr)
    plaus = Plausibility(Xtr, b.c["mad"])
    per, summary = [], []
    for v in variants:
        t0 = time.perf_counter()
        res = run_variant(b.model, b.c["mad"], bounds, v, ids, records, t)
        found = np.array([r["status"] == "found" for r in res])
        df = evaluate(v.name, [r["cf_true"] for r in res], records, ids, stages, risk0, b, t, alt, plaus, found)
        raw = pd.DataFrame([r["cf"] for r in res])
        pend = raw["total_land_parcels"] - raw["acquired_land_parcels"]
        df["raw_identity_violation"] = ((pend != raw["pending_land_parcels"])
                                        | ((np.round(pend / raw["total_land_parcels"] * 100, 2)
                                            - raw["land_pending_percent"]).abs() > 0.011)).to_numpy()
        df["claimed_valid"] = [r["claimed_valid"] for r in res]
        df["effort_all"] = [r["effort_all"] for r in res]
        df["n_changed_all"] = [r["n_changed_all"] for r in res]
        df["seconds"] = [r["seconds"] for r in res]
        per.append(df)
        vv = df[df.valid]
        summary.append({
            **asdict(v), "n": len(df), "found_rate": float(found.mean()),
            "claimed_validity": float(df.claimed_valid.mean()), "validity": float(df.valid.mean()),
            "median_effort": float(df.effort.median()), "median_effort_incl_immutables": float(df.effort_all.median()),
            "mean_features_changed": float(df.n_changed_all.mean()), "plausible_rate": float(df.plausible.mean()),
            "immutable_violation_rate": float((df.immutable_violations > 0).mean()),
            "direction_violation_rate": float((df.direction_violations > 0).mean()),
            "raw_identity_violation_rate": float(df.raw_identity_violation.mean()),
            "robustness": float(df.robustness.mean()), "bootstrap_validity": float(df.bootstrap_validity.mean()),
            "robustness_valid_only": float(vv.robustness.mean()) if len(vv) else None,
            "mean_seconds_per_project_parallel_worker": float(df.seconds.mean()),
            "wall_seconds": time.perf_counter() - t0,
        })
        log.info("ablation %s: validity %.3f, median effort %.3f, robustness %.3f (%.0fs)", v.name,
                 summary[-1]["validity"], summary[-1]["median_effort"], summary[-1]["robustness"],
                 summary[-1]["wall_seconds"])
    allp = pd.concat(per, ignore_index=True)
    full = allp[allp.method == "full"].set_index("project_id")
    tests = []
    for v in variants:
        if v.name == "full":
            continue
        o = allp[allp.method == v.name].set_index("project_id").loc[full.index]
        e = wilcoxon_paired(o.effort.to_numpy(), full.effort.to_numpy())
        r = wilcoxon_paired(o.robustness.to_numpy(), full.robustness.to_numpy())
        tests.append({"variant": v.name, "effort_median_diff_vs_full": e["median_diff"], "effort_p": e["p_value"],
                      "effort_rank_biserial": e["rank_biserial"], "robustness_median_diff_vs_full": r["median_diff"],
                      "robustness_p": r["p_value"], "robustness_rank_biserial": r["rank_biserial"]})
    return summary, allp, tests, len(ids), t


def run(ctx: Context) -> None:
    t_all = time.perf_counter()
    summary, allp, tests, n, t = evaluate_variants(ctx, VARIANTS)
    save_csv("ablation_recourse_per_project.csv", allp.drop(columns=["features_changed"]))
    save_json("ablation_recourse.json", {
        "n_projects": n, "threshold": t, "full_margin": FULL_MARGIN,
        "grid_levels": LEVELS, "reverse_level": REVERSE_LEVEL, "immutable_levels": IMMUTABLE_LEVELS,
        "validity_definition": "true project (derived fields recomputed) scores below the decision threshold",
        "variants": summary, "paired_tests_vs_full": tests, "runtime_seconds": time.perf_counter() - t_all,
    })
    add_violation_columns()


SAMPLE_N = 300
SAMPLE_SEED = 42


def run_fallback(ctx: Context) -> None:
    """Fallback when variant (e) is too slow: variants full..(d) on all flagged projects, and
    variant (e) together with the full method on a fixed random sample (seed 42, n = 300)."""
    t_all = time.perf_counter()
    main = [v for v in VARIANTS if v.name != "no_locks"]
    summary, allp, tests, n, t = evaluate_variants(ctx, main)
    save_csv("ablation_recourse_per_project.csv", allp.drop(columns=["features_changed"]))
    n_flagged = n
    pick = np.sort(np.random.default_rng(SAMPLE_SEED).choice(n_flagged, size=SAMPLE_N, replace=False))
    samp = [v for v in VARIANTS if v.name in ("full", "no_locks")]
    s_summary, s_allp, s_tests, s_n, _ = evaluate_variants(ctx, samp, pick)
    save_csv("ablation_recourse_sampled_per_project.csv", s_allp.drop(columns=["features_changed"]))
    save_json("ablation_recourse.json", {
        "n_projects": n, "threshold": t, "full_margin": FULL_MARGIN,
        "grid_levels": LEVELS, "reverse_level": REVERSE_LEVEL, "immutable_levels": IMMUTABLE_LEVELS,
        "validity_definition": "true project (derived fields recomputed) scores below the decision threshold",
        "variants": summary, "paired_tests_vs_full": tests,
        "sampled": {"n_projects": s_n, "seed": SAMPLE_SEED, "sampled_from": n_flagged,
                    "reason": "variant (e) exceeded the 45-minute limit on all flagged projects",
                    "variants": s_summary, "paired_tests_vs_full": s_tests},
        "runtime_seconds": time.perf_counter() - t_all,
    })
    add_violation_columns()
