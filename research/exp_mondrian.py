"""E15 - class-conditional (Mondrian) conformal prediction alongside the standard split conformal.

Both are calibrated on the same validation split and evaluated on the same
test predictions (``test_predictions.csv``, column ``p_production``) at every
alpha in ``exp_production.ALPHAS``. Coverage is reported separately for
delayed and non-delayed projects. "Uncertain" follows the app's labelling:
both labels in the set, or the empty set; the two cases are also reported
separately. CIs: percentile bootstrap over the test projects (1,000
resamples, seed 42), the same resamples as the existing conformal CIs.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from bhoomiguard import config as C
from bhoomiguard.conformal import MondrianConformal, SplitConformal

from .bootstrap import N_RESAMPLES, interval, resample_indices
from .common import RESULTS, Context, save_csv, save_json
from .exp_production import ALPHAS

log = logging.getLogger(__name__)
MAIN_ALPHA = 0.10


def _stats(cp, p: np.ndarray, y: np.ndarray, idx: np.ndarray) -> dict:
    has0, has1 = cp.sets(p)
    cov = np.where(y == 1, has1, has0).astype(float)
    both = (has0 & has1).astype(float)
    empty = (~has0 & ~has1).astype(float)
    unc = both + empty
    size = has0.astype(float) + has1.astype(float)
    d = y == 1

    def m(x):
        return interval(x.mean(), x[idx].mean(axis=1))

    def cm(x, mask):
        return interval(x[mask].mean(), np.array([x[i][mask[i]].mean() for i in idx]))

    return {"coverage": m(cov), "coverage_delayed": cm(cov, d), "coverage_not_delayed": cm(cov, ~d),
            "share_labelled_uncertain": m(unc), "share_uncertain_both": m(both), "share_empty": m(empty),
            "mean_set_size": m(size)}


def run(ctx: Context) -> None:
    b = ctx.bundle
    tp = pd.read_csv(RESULTS / "test_predictions.csv")
    y, p = tp.y.to_numpy().astype(int), tp.p_production.to_numpy()
    idx = resample_indices(len(y))
    p_va, y_va = np.asarray(b.c["val_p"]), np.asarray(b.c["val_y"])
    out, rows = {}, []
    for a in ALPHAS:
        k = f"{a:.2f}"
        sp, mo = SplitConformal.fit(p_va, y_va, a), MondrianConformal.fit(p_va, y_va, a)
        out[k] = {"standard": {"qhat": sp.qhat, **_stats(sp, p, y, idx)},
                  "mondrian": {"qhat_no_delay": mo.qhat_no_delay, "qhat_delay": mo.qhat_delay, **_stats(mo, p, y, idx)}}
        for name, d in out[k].items():
            rows.append({"alpha": a, "target_coverage": 1 - a, "method": name,
                         **{c: (v["estimate"] if isinstance(v, dict) else v) for c, v in d.items()}})
    save_csv("conformal_mondrian.csv", pd.DataFrame(rows))
    mo = MondrianConformal.fit(p_va, y_va, MAIN_ALPHA)
    save_json("conformal_mondrian.json", {
        "main_alpha": MAIN_ALPHA, "n_test": int(len(y)), "n_calibration": int(len(y_va)),
        "n_calibration_delayed": mo.n_calibration_delay, "n_calibration_not_delayed": mo.n_calibration_no_delay,
        "calibration_split": "validation", "score": "1 - p(label)",
        "uncertain_definition": "both labels in the prediction set, or the empty set (as labelled in the app)",
        "ci": {"method": "percentile bootstrap", "n_resamples": N_RESAMPLES, "level": 0.95, "seed": C.SEED},
        "by_alpha": out,
    })
