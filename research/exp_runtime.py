"""Runtime per project of each advice method (single process, same machine).

Every method runs sequentially on the same seeded sample of flagged test
projects. One-off setup (SHAP explainer, NUN candidate set, DiCE explainer)
is timed separately from the per-project cost. One warm-up call per method is
excluded from the statistics.
"""
from __future__ import annotations

import logging
import os
import platform
import subprocess
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from bhoomiguard import config as C
from bhoomiguard import rules
from bhoomiguard.data import features, target
from bhoomiguard.explain import ShapExplainer
from bhoomiguard.recourse import RecourseEngine

from . import dice_runner
from .common import Context, save_csv, save_json
from .exp_advice import actionable_shap, flagged_test, nearest_unlike, shap_top_k

log = logging.getLogger(__name__)
N_SAMPLE = 200


def cpu_name() -> str:
    """Human-readable CPU model (falls back to platform.processor())."""
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if platform.system() == "Linux":
            for line in open("/proc/cpuinfo", encoding="utf8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:  # pragma: no cover - best effort only
        pass
    return platform.processor() or "unknown"


def machine() -> dict:
    return {"cpu": cpu_name(), "logical_cores": os.cpu_count(), "platform": platform.platform(),
            "python": platform.python_version(), "implementation": platform.python_implementation(),
            "numpy": version("numpy"), "scikit-learn": version("scikit-learn"), "dice-ml": version("dice-ml")}


def time_method(fn, items: list) -> np.ndarray:
    fn(items[0])  # warm-up, excluded
    out = np.zeros(len(items))
    for i, it in enumerate(items):
        t0 = time.perf_counter()
        fn(it)
        out[i] = time.perf_counter() - t0
    return out


def run(ctx: Context) -> None:
    b, t = ctx.bundle, ctx.threshold
    Xtr, ytr = features(ctx.train), target(ctx.train)
    Xf, ids, stages, records, risk0 = flagged_test(ctx)
    rng = np.random.default_rng(C.SEED)
    pick = np.sort(rng.choice(len(records), size=min(N_SAMPLE, len(records)), replace=False))
    sample = [(ids[i], records[i]) for i in pick]
    thr = b.c["rule_thresholds"]
    setup: dict[str, float] = {}
    times: dict[str, np.ndarray] = {}

    eng = b.engine(margin=0.0)
    eng05 = b.engine(margin=0.05)
    times["ours"] = time_method(lambda it: eng.find(it[1], t), sample)
    times["ours_margin_0.05"] = time_method(lambda it: eng05.find(it[1], t), sample)
    times["rule_minimum"] = time_method(lambda it: rules.rule_minimum(it[1], thr), sample)
    times["rule_full"] = time_method(lambda it: rules.rule_full(it[1], thr), sample)
    times["maximal"] = time_method(lambda it: eng.maximal_action(it[1]), sample)

    t0 = time.perf_counter()
    ex = ShapExplainer(b.model, b.c["shap_background"])
    setup["shap_explainer"] = time.perf_counter() - t0
    for k in (1, 2, 3):
        def shap_k(it, k=k):
            g, _ = ex.explain(pd.DataFrame([it[1]])[C.FEATURES])
            return shap_top_k(eng, [it[1]], actionable_shap(g), k)
        times[f"shap_top{k}"] = time_method(shap_k, sample)

    t0 = time.perf_counter()
    cand = Xtr[b.predict_proba(Xtr) < t].reset_index(drop=True)
    setup["nun_candidate_set"] = time.perf_counter() - t0
    times["nun"] = time_method(lambda it: nearest_unlike([it[1]], cand, b.c["mad"]), sample)

    ok, info = dice_runner.available()
    if ok:
        train_xy = Xtr[C.FEATURES].copy()
        train_xy["y"] = ytr
        t0 = time.perf_counter()
        dexp = dice_runner.make_explainer(b.model, train_xy, t)
        setup["dice_explainer"] = time.perf_counter() - t0
        times["dice"] = time_method(lambda it: dice_runner.counterfactual(dexp, it[1], t, C.SEED, it[0]), sample)
    else:
        log.error("DiCE unavailable for runtime: %s", info)

    rows = []
    for m, s in times.items():
        rows.append({"method": m, "n": len(s), "mean_seconds": float(s.mean()), "median_seconds": float(np.median(s)),
                     "p95_seconds": float(np.quantile(s, 0.95)), "max_seconds": float(s.max()),
                     "total_seconds": float(s.sum())})
    per = pd.DataFrame({"project_id": [ids[i] for i in pick], **{m: s for m, s in times.items()}})
    save_csv("runtime_per_project.csv", per)
    save_csv("runtime.csv", pd.DataFrame(rows))
    save_json("runtime.json", {
        "machine": machine(), "n_projects": len(sample), "sample_seed": C.SEED, "sampled_from": len(records),
        "execution": "single process, sequential, one warm-up call per method excluded",
        "per_project_scope": {
            "ours": "full recourse search (grid + tightening, model evaluations included)",
            "rule_minimum/rule_full/maximal": "plan construction only (no model call needed)",
            "shap_topk": "SHAP for the project + plan construction",
            "nun": "nearest search over the precomputed candidate set",
            "dice": "one DiCE random counterfactual (explainer reused)",
        },
        "setup_seconds": setup, "methods": rows, "dice_available": ok,
    })
