"""Fit a temperature on held-out model logits."""
from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def nll(logits: Sequence[np.ndarray], gold: np.ndarray, t: float) -> float:
    total = 0.0
    for z, g in zip(logits, gold, strict=True):
        s = z / t
        m = s.max()
        total += np.log(np.exp(s - m).sum()) + m - s[g]
    return total / len(gold)


def fit_temperature(logits: Sequence[np.ndarray], gold: np.ndarray) -> float:
    res = minimize_scalar(
        lambda lt: nll(logits, gold, float(np.exp(lt))),
        bounds=(-4, 4),
        method="bounded",
        options={"xatol": 1e-5},
    )
    return float(np.exp(res.x))
