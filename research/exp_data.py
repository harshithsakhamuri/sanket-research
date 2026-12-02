"""E0 - dataset profile, group delay rates with Wilson CIs and homogeneity tests."""
from __future__ import annotations

import pandas as pd

from bhoomiguard import config as C
from bhoomiguard.data import dataset_sha256
from bhoomiguard.datacheck import dataset_report

from .common import Context, save_csv, save_json


def run(ctx: Context) -> None:
    rep = dataset_report(ctx.df)
    rep["data_sha256"] = dataset_sha256()
    rep["data_path"] = str(C.DATA_PATH.relative_to(C.PROJECT_ROOT))
    rep["split_sizes"] = {"train": len(ctx.train), "validation": len(ctx.val), "test": len(ctx.test)}
    rep["split_stage_counts"] = {
        name: part["current_stage"].value_counts().sort_index().to_dict()
        for name, part in (("train", ctx.train), ("validation", ctx.val), ("test", ctx.test))
    }
    save_json("dataset_profile.json", rep)
    save_csv("district_rates.csv", pd.DataFrame(rep["per_district"]))
    save_csv("stage_rates.csv", pd.DataFrame(rep["per_stage"]))
