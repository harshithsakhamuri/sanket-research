"""E1 - repeated stratified 5x3 CV benchmark exported as CSV tables."""
from __future__ import annotations

import pandas as pd

from bhoomiguard.benchmark import pairwise_tests

from .common import Context, save_csv, save_json


def run(ctx: Context) -> None:
    b = ctx.benchmark
    per_fold = pd.DataFrame(b["per_fold"])
    save_csv("cv_benchmark_folds.csv", per_fold)
    save_csv("cv_benchmark_summary.csv", pd.DataFrame(b["summary"]))
    tests = pd.DataFrame(pairwise_tests(per_fold, b["selected_model"], ["auc", "pr_auc", "brier", "ece"]))
    save_csv("cv_nadeau_bengio.csv", tests)
    summary = pd.DataFrame(b["summary"])
    top = summary.iloc[:3]["model"].tolist()
    top_pairs = []
    for i, a in enumerate(top):
        for bname in top[i + 1:]:
            sub = per_fold[per_fold.model.isin([a, bname])]
            top_pairs += [t for t in pairwise_tests(sub, a, ["auc", "brier"]) if t["other"] == bname]
    save_json("cv_selection.json", {
        "selected_model": b["selected_model"], "selection_rule": b["selection_rule"],
        "top3": top, "top3_pairwise_nadeau_bengio": top_pairs,
        "runtime_seconds": b["runtime_seconds"], "data_sha256": b["data_sha256"],
    })
