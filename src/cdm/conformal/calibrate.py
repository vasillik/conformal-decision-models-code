"""Split conformal thresholds: pooled and Mondrian (group-conditional).

Guarantees, with calibration and test exchangeable:
- pooled: P(y in C) >= 1 - alpha, marginally over the calibration mix;
- Mondrian by group g: P(y in C | g) >= 1 - alpha for every predefined g, with
  exchangeability **within** each group. When a group has n_g < (1 - alpha) / alpha
  calibration items (about 9 at alpha = 0.1), its threshold is +inf and sets are full.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np

from cdm.conformal.arrays import factorize


def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score, or +inf if that exceeds n."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.size
    rank = int(np.ceil((n + 1) * (1 - alpha) - 1e-12))
    if rank > n or n == 0:
        return np.inf
    return float(s[rank - 1])


def min_group_size(alpha: float) -> int:
    """Smallest calibration size giving a finite threshold."""
    return int(np.ceil((1 - alpha) / alpha - 1e-12))


def pooled_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    return conformal_quantile(cal_scores, alpha)


def mondrian_thresholds(
    cal_scores: np.ndarray, cal_groups: Sequence[Hashable], alpha: float
) -> dict[Hashable, float]:
    codes, keys = factorize(cal_groups)
    return {g: conformal_quantile(cal_scores[codes == c], alpha) for c, g in enumerate(keys)}


def thresholds_for(test_groups: Sequence[Hashable], table: dict[Hashable, float]) -> np.ndarray:
    """Per-item thresholds; a test group unseen in calibration gets +inf (full sets)."""
    return np.array([table.get(g, np.inf) for g in test_groups], dtype=np.float64)


def prediction_sets(scores: np.ndarray, mask: np.ndarray, q: float | np.ndarray) -> np.ndarray:
    """Boolean (n, K_max) membership matrix: option j in C_i iff score <= q_i."""
    q = np.broadcast_to(np.asarray(q, dtype=np.float64), (scores.shape[0],))
    return mask & (scores <= q[:, None])
