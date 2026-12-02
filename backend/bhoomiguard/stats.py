"""Statistical tests and intervals used by analytics and the research pipeline."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as st


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95 % interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate_table(df: pd.DataFrame, by: str, y: np.ndarray) -> list[dict]:
    """Delay rate, sample size and Wilson CI per group."""
    tmp = pd.DataFrame({by: df[by].to_numpy(), "y": y})
    rows = []
    for key, g in tmp.groupby(by, sort=True):
        n, k = len(g), int(g["y"].sum())
        lo, hi = wilson_ci(k, n)
        rows.append({by: str(key), "n": int(n), "delayed": k, "rate": k / n, "ci_low": lo, "ci_high": hi})
    return rows


def chi2_homogeneity(df: pd.DataFrame, by: str, y: np.ndarray) -> dict:
    """Chi-square test that the delay rate is equal across groups (+ Cramer's V)."""
    table = pd.crosstab(df[by].to_numpy(), y)
    chi2, p, dof, expected = st.chi2_contingency(table.to_numpy(), correction=False)
    n = table.to_numpy().sum()
    v = math.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {
        "chi2": float(chi2), "dof": int(dof), "p_value": float(p), "cramers_v": float(v),
        "min_expected_count": float(expected.min()),
        "distinguishable_at_0_05": bool(p < 0.05),
    }


def nadeau_bengio(diff: np.ndarray, n_train: int, n_test: int) -> dict:
    """Corrected resampled t-test (Nadeau & Bengio, 2003) on per-fold score differences."""
    d = np.asarray(diff, dtype=float)
    k = len(d)
    mean = float(d.mean())
    var = float(d.var(ddof=1))
    corrected = (1.0 / k + n_test / n_train) * var
    if corrected <= 0:
        return {"mean_diff": mean, "t": float("nan"), "p_value": float("nan"), "dof": k - 1}
    t = mean / math.sqrt(corrected)
    p = 2 * st.t.sf(abs(t), df=k - 1)
    return {"mean_diff": mean, "t": float(t), "p_value": float(p), "dof": k - 1}


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired Wilcoxon signed-rank test with matched-pairs rank-biserial effect size.

    Positive effect size means ``a`` tends to be larger than ``b``.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    d = d[np.isfinite(d)]
    nz = d[d != 0]
    if len(nz) == 0:
        return {"n_pairs": int(len(d)), "n_nonzero": 0, "statistic": float("nan"),
                "p_value": 1.0, "rank_biserial": 0.0, "median_diff": float(np.median(d)) if len(d) else float("nan")}
    ranks = st.rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    res = st.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    return {
        "n_pairs": int(len(d)), "n_nonzero": int(len(nz)),
        "statistic": float(res.statistic), "p_value": float(res.pvalue),
        "rank_biserial": (w_plus - w_minus) / (w_plus + w_minus),
        "median_diff": float(np.median(d)),
    }


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar test for paired binary outcomes."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    p = float(st.binomtest(n01, n, 0.5).pvalue) if n > 0 else 1.0
    return {"a_only": n01, "b_only": n10, "p_value": p}
