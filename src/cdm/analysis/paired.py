"""One randomly assigned list per calibration request, paired evaluation on all six.

Order within each row is R5, N5, R10, N10, R20, N20. An experiment shares the
same item split and assignment across all scores, models and threshold rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cdm.conformal.calibrate import conformal_quantile

K = np.repeat([5, 10, 20], 2)
CELL = np.arange(6)
SEED = 20261219


@dataclass(frozen=True)
class Draw:
    calibration: np.ndarray
    test: np.ndarray

    @classmethod
    def sample(cls, n: int, n_cal: int, rep: int) -> Draw:
        rng = np.random.default_rng([SEED, rep])
        p = rng.permutation(n)
        return cls(6 * p[:n_cal] + rng.integers(6, size=n_cal), p[n_cal:])

    def subset(self, budget: int) -> Draw:
        if not 0 < budget <= len(self.calibration):
            raise ValueError("budget outside available calibration sample")
        return Draw(self.calibration[:budget], self.test)


def grouping_codes(high_similarity: np.ndarray) -> dict[str, np.ndarray]:
    """The proxy partition uses the list alone. Group labels always start at zero."""
    return {
        "pool": CELL * 0,
        "K": CELL // 2,
        "generator": CELL % 2,
        "joint": CELL,
        "proxy": 2 * (CELL // 2) + high_similarity,
    }


def thresholds(gold: np.ndarray, draw: Draw, codes: np.ndarray, alpha: float) -> np.ndarray:
    """Thresholds for the six columns (or all rows for item-dependent groups)."""
    idx = draw.calibration
    scores = gold.ravel()[idx]
    cal_groups = codes[idx % 6] if codes.ndim == 1 else codes.ravel()[idx]
    table = np.array(
        [conformal_quantile(scores[cal_groups == g], alpha) for g in range(int(codes.max()) + 1)]
    )
    return table[codes]


def measure(hit: np.ndarray, size: np.ndarray) -> dict[str, np.ndarray]:
    """Column means and equal-mixture means. Error is conditional on a singleton."""
    one = size == 1
    wrong = one & ~hit
    result = {}
    for key, values in {
        "coverage": hit,
        "size": size,
        "relative": size / K,
        "empty": size == 0,
        "singleton": one,
        "wrong_single": wrong,
        "full": size == K,
        "wrong_multi": (size > 1) & ~hit,
    }.items():
        avg = values.mean(axis=0)
        result[key] = np.append(avg, avg.mean())
    den = result["singleton"]
    result["risk"] = np.divide(result["wrong_single"], den, out=np.full(7, np.nan), where=den > 0)
    return result


@dataclass(frozen=True)
class Scores:
    gold: np.ndarray
    labels: np.ndarray
    mask: np.ndarray

    @classmethod
    def create(cls, scores: np.ndarray, gold_idx: np.ndarray, mask: np.ndarray) -> Scores:
        y = scores[np.arange(len(scores)), gold_idx]
        return cls(y.reshape(-1, 6), scores.reshape(-1, 6, 20), mask.reshape(-1, 6, 20))

    def evaluate(self, draw: Draw, codes: np.ndarray, alpha: float) -> dict:
        q = thresholds(self.gold, draw, codes, alpha)
        hit = (self.gold <= q)[draw.test]
        size = ((self.labels <= q[..., None]) & self.mask).sum(axis=2)[draw.test]
        return measure(hit, size)
