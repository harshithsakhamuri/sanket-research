"""Shared helpers: paths, I/O, the production bundle and the evaluation context."""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bhoomiguard import config as C
from bhoomiguard.benchmark import load_or_run_benchmark
from bhoomiguard.bundle import ModelBundle
from bhoomiguard.data import dataset_sha256, features, load_dataset, split_indices, target
from bhoomiguard.training import train_bundle

RESULTS = C.RESULTS_DIR
FIGURES = C.FIGURES_DIR
ARTIFACTS = RESULTS / "artifacts"
BUNDLE_PATH = ARTIFACTS / "production_bundle.joblib"
log = logging.getLogger("research")


def setup_logging() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt,
                        handlers=[logging.StreamHandler(), logging.FileHandler(RESULTS / "research_log.txt", mode="a")])
    for noisy in ("matplotlib", "PIL", "shap", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def save_json(name: str, obj: Any) -> Path:
    path = RESULTS / name
    path.write_text(json.dumps(_clean(obj), indent=2))
    log.info("wrote %s", path.relative_to(C.PROJECT_ROOT))
    return path


def load_json(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


def save_csv(name: str, df: pd.DataFrame) -> Path:
    path = RESULTS / name
    df.to_csv(path, index=False)
    log.info("wrote %s", path.relative_to(C.PROJECT_ROOT))
    return path


@dataclass
class Context:
    """Data, split and the production bundle shared by all experiments."""

    df: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    bundle: ModelBundle
    benchmark: dict

    @property
    def threshold(self) -> float:
        return float(self.bundle.c["default_threshold"]["threshold"])

    @property
    def Xte(self) -> pd.DataFrame:
        return features(self.test)

    @property
    def yte(self) -> np.ndarray:
        return target(self.test)


def get_benchmark(df: pd.DataFrame) -> dict:
    return load_or_run_benchmark(RESULTS / "cv_benchmark.json", df)


def get_context(retrain: bool = False) -> Context:
    """Load (or train) the production bundle; retrain if the CSV hash changed."""
    df = load_dataset()
    bench = get_benchmark(df)
    bundle = None
    if BUNDLE_PATH.is_file() and not retrain:
        b = ModelBundle.load(BUNDLE_PATH)
        meta = b.metadata
        if (meta["data_sha256"] == dataset_sha256() and meta["seed"] == C.SEED
                and b.c["model_name"] == bench["selected_model"]):
            bundle = b
            log.info("Using cached production bundle %s", BUNDLE_PATH)
    if bundle is None:
        comps = train_bundle(df, bench["selected_model"], benchmark=bench)
        bundle = ModelBundle(comps)
        bundle.save(BUNDLE_PATH)
    s = split_indices(df)
    return Context(df=df, train=df.iloc[s.train].reset_index(drop=True),
                   val=df.iloc[s.val].reset_index(drop=True),
                   test=df.iloc[s.test].reset_index(drop=True), bundle=bundle, benchmark=bench)
