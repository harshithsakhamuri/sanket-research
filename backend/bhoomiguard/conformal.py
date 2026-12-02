"""Split conformal prediction for the binary delay label (LAC score 1 - p(y))."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

LABEL_DELAY = "delay"
LABEL_NO_DELAY = "no delay"
LABEL_UNCERTAIN = "uncertain"


@dataclass
class SplitConformal:
    """Fitted split-conformal classifier for calibrated delay probabilities."""

    alpha: float
    qhat: float
    n_calibration: int

    @classmethod
    def fit(cls, p_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> "SplitConformal":
        """Compute the finite-sample corrected quantile of non-conformity scores."""
        p = np.asarray(p_cal, dtype=float)
        y = np.asarray(y_cal, dtype=int)
        n = len(y)
        if n == 0:
            raise ValueError("Empty calibration set")
        scores = np.where(y == 1, 1.0 - p, p)
        level = math.ceil((n + 1) * (1 - alpha)) / n
        if level > 1:
            raise ValueError(f"Calibration set of size {n} too small for alpha={alpha}")
        qhat = float(np.quantile(scores, level, method="higher"))
        return cls(alpha=float(alpha), qhat=qhat, n_calibration=n)

    def sets(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Boolean membership of (no-delay, delay) in each prediction set."""
        p = np.asarray(p, dtype=float)
        return (p <= self.qhat), ((1.0 - p) <= self.qhat)

    def labels(self, p: np.ndarray) -> list[str]:
        """'delay', 'no delay' or 'uncertain' (both labels, or the empty set)."""
        has0, has1 = self.sets(p)
        out = []
        for a, b in zip(has0, has1):
            if b and not a:
                out.append(LABEL_DELAY)
            elif a and not b:
                out.append(LABEL_NO_DELAY)
            else:
                out.append(LABEL_UNCERTAIN)
        return out

    def evaluate(self, p: np.ndarray, y: np.ndarray) -> dict:
        """Empirical coverage, set sizes and class-conditional coverage on held-out data."""
        y = np.asarray(y, dtype=int)
        has0, has1 = self.sets(p)
        covered = np.where(y == 1, has1, has0)
        size = has0.astype(int) + has1.astype(int)
        return {
            "alpha": self.alpha,
            "target_coverage": 1 - self.alpha,
            **({"qhat": self.qhat} if hasattr(self, "qhat") else
               {"qhat_no_delay": self.qhat_no_delay, "qhat_delay": self.qhat_delay}),
            "n": int(len(y)),
            "coverage": float(covered.mean()),
            "coverage_delayed": float(covered[y == 1].mean()) if (y == 1).any() else None,
            "coverage_not_delayed": float(covered[y == 0].mean()) if (y == 0).any() else None,
            "mean_set_size": float(size.mean()),
            "share_singleton": float((size == 1).mean()),
            "share_uncertain_both": float((size == 2).mean()),
            "share_empty": float((size == 0).mean()),
            "singleton_accuracy": float(covered[size == 1].mean()) if (size == 1).any() else None,
        }

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MondrianConformal:
    """Class-conditional (Mondrian) split conformal: one quantile per true label.

    Label ``k`` enters the set when ``1 - p(k) <= qhat_k``, where ``qhat_k`` is the
    finite-sample corrected (1 - alpha) quantile of the scores of calibration
    projects whose true label is ``k``. This gives ``P(y in set | y = k) >= 1 - alpha``
    for each class separately, instead of only on average.
    """

    alpha: float
    qhat_no_delay: float
    qhat_delay: float
    n_calibration_no_delay: int
    n_calibration_delay: int

    @staticmethod
    def _q(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            raise ValueError("Empty calibration class")
        level = math.ceil((n + 1) * (1 - alpha)) / n
        if level > 1:
            raise ValueError(f"Calibration class of size {n} too small for alpha={alpha}")
        return float(np.quantile(scores, level, method="higher"))

    @classmethod
    def fit(cls, p_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> "MondrianConformal":
        p = np.asarray(p_cal, dtype=float)
        y = np.asarray(y_cal, dtype=int)
        return cls(alpha=float(alpha), qhat_no_delay=cls._q(p[y == 0], alpha), qhat_delay=cls._q(1.0 - p[y == 1], alpha),
                   n_calibration_no_delay=int((y == 0).sum()), n_calibration_delay=int((y == 1).sum()))

    def sets(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(p, dtype=float)
        return (p <= self.qhat_no_delay), ((1.0 - p) <= self.qhat_delay)

    labels = SplitConformal.labels
    evaluate = SplitConformal.evaluate

    def to_dict(self) -> dict:
        return asdict(self)
