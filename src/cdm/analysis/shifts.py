"""Sensitivity checks for the six paired intent lists per request.

The three sizes are ordered 5, 10, 20. Each size has random then nearest lists.
Only the mixture experiment has a known target/source density ratio. The other
two transfers put mass on unsupported cells and have no such guarantee.
"""

from __future__ import annotations

import numpy as np

from cdm.analysis.paired import CELL, SEED, Draw, K, Scores
from cdm.conformal.calibrate import conformal_quantile

# Each row represents a target law on K, up to scale. The source law is uniform.
MIXES = {
    "uniform": (1, 1, 1),
    "mostly5": (8, 1, 1),
    "mostly10": (1, 8, 1),
    "mostly20": (1, 1, 8),
}


def weighted_thresholds(
    scores: np.ndarray, cal_weights: np.ndarray, test_weights: np.ndarray, alpha: float
) -> np.ndarray:
    """Weighted split CP. Each test point contributes its own atom at +infinity.

    The known ratios in this experiment are scaled to positive integers, so the
    cumulative mass is exact even at a quantile boundary.
    """
    if scores.ndim != 1 or scores.shape != cal_weights.shape or not np.isfinite(scores).all():
        raise ValueError("one finite score and weight per calibration item required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    for w in [cal_weights, test_weights]:
        if w.ndim != 1 or not np.issubdtype(w.dtype, np.integer) or (w <= 0).any():
            raise ValueError("use positive integer masses on supported options")
    order = scores.argsort()
    cumulative = cal_weights[order].cumsum()
    ranks = np.ceil((cal_weights.sum() + test_weights) * (1 - alpha) - 1e-12)
    return np.append(scores[order], np.inf)[np.searchsorted(cumulative, ranks)]


def hierarchical_threshold(panel: np.ndarray, alpha: float) -> float:
    """HCP on a rectangular panel. Each calibration request has total mass m.

    Select a uniform variant of a new request. As in HCP, the entire new
    request's mass m enters the quantile at +infinity.
    """
    if panel.ndim != 2 or not panel.shape[1]:
        raise ValueError("expected requests by variants")
    n, m = panel.shape
    return float(
        weighted_thresholds(panel.ravel(), np.ones(n * m, dtype=int), np.array([m]), alpha)[0]
    )


def holdout_cells(n: int, rep: int) -> np.ndarray:
    """Three experiments. One uniform supported variant per calibration ID."""
    rng = np.random.default_rng([SEED, rep, 2])
    return np.array([rng.choice(CELL[K != k], size=n) for k in K[::2]])


def rules(gold: np.ndarray, draw: Draw, rep: int, alpha: float) -> dict[str, np.ndarray]:
    """One threshold for each of the six *test* cells within a scenario."""
    ids, cell = np.divmod(draw.calibration, 6)
    panel = gold[ids]
    assigned = gold[ids, cell]
    by_k = [conformal_quantile(assigned[K[cell] == k], alpha) for k in K[::2]]
    joint = [conformal_quantile(assigned[cell == j], alpha) for j in CELL]
    # The next six source-specific quantiles are separate calibration runs:
    # each uses all calibration request IDs but only one list per ID.
    matched = np.array([conformal_quantile(column, alpha) for column in panel.T])
    unseen = [
        conformal_quantile(gold[ids, supported], alpha)
        for supported in holdout_cells(ids.size, rep)
    ]
    table = {
        "pool": np.full(6, conformal_quantile(assigned, alpha)),
        "mondrian_k": np.repeat(by_k, 2),
        "mondrian_joint": np.array(joint),
        "hcp": np.full(6, hierarchical_threshold(panel, alpha)),
        "naive_all": np.full(6, conformal_quantile(panel.ravel(), alpha)),
        "matched": matched,
        "swap": matched[CELL ^ 1],
        "unseen_pool": np.repeat(unseen, 2),
        "unseen_mondrian_k": np.full(6, conformal_quantile(np.array([]), alpha)),
    }
    for name, masses in MIXES.items():
        w = np.repeat(masses, 2)
        table[f"weighted_{name}"] = weighted_thresholds(assigned, w[cell], w, alpha)
    return table


def cell_metrics(scores: Scores, draw: Draw, rep: int, alpha: float) -> dict[str, np.ndarray]:
    """Per-split metrics, each of shape (6 cells, metrics)."""
    table = rules(scores.gold, draw, rep, alpha)
    y = scores.gold[draw.test]
    z = scores.labels[draw.test]
    mask = scores.mask[draw.test]
    result = {}
    for key, q in table.items():
        hit = y <= q
        size = ((z <= q[:, None]) & mask).sum(axis=2)
        # Keep each denominator explicit when aggregating across a target mixture.
        values = (hit, size, size == 0, size == 1, (size == 1) & ~hit, size == K)
        result[key] = np.array([v.mean(axis=0) for v in values]).T
    return result


def summarize(series: np.ndarray, weights: np.ndarray) -> dict:
    """Over re-splits: mean metrics and 5th/95th percentiles for coverage.

    The selective error is computed within a split after mixing cells. It is
    undefined if no list in that mixture yields a singleton.
    """
    mixture = (series * weights[None, :, None]).sum(axis=1) / weights.sum()
    cov, size, empty, singleton, wrong, full = mixture.T
    valid = singleton > 0
    return {
        "coverage": float(cov.mean()),
        "p05": float(np.quantile(cov, 0.05)),
        "p95": float(np.quantile(cov, 0.95)),
        "size": float(size.mean()),
        "empty": float(empty.mean()),
        "singleton": float(singleton.mean()),
        "wrong_single": float(wrong.mean()),
        "full": float(full.mean()),
        "risk": float((wrong[valid] / singleton[valid]).mean()) if valid.any() else None,
        "risk_defined": int(valid.sum()),
    }
