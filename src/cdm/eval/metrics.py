"""Per-group metrics for conformal prediction sets, with a paired bootstrap over base items.

Every metric is a ratio of sums over items, ``sum(w * num) / sum(w * den)``:

| metric       | num                    | den            |
|--------------|------------------------|----------------|
| coverage     | gold in C              | 1              |
| size         | abs(C)                 | 1              |
| rel_size     | abs(C) / K             | 1              |
| empty        | abs(C) = 0             | 1              |
| singleton    | abs(C) = 1             | 1              |
| full         | abs(C) = K             | 1              |
| auto_rate    | abs(C) = 1             | 1              |  (auto-routing rate)
| auto_error   | abs(C) = 1, gold not in C | abs(C) = 1  |  (error among auto-routed)

With unit weights this gives the point estimates. The bootstrap resamples **base items**
with replacement (all variants of a base item move together) and turns the draw into
per-item weights, so every group and every procedure in a replicate sees the same
resampled items; differences between procedures or groups are therefore paired.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from cdm.conformal.arrays import factorize

ALL = "all"
METRICS = (
    "coverage",
    "size",
    "rel_size",
    "empty",
    "singleton",
    "full",
    "auto_rate",
    "auto_error",
)


@dataclass(frozen=True)
class Items:
    """Test items shared by all procedures being compared."""

    base_ids: Sequence[Hashable]
    groups: Sequence[Hashable]
    k: np.ndarray  # (n,) option count
    gold_idx: np.ndarray  # (n,) index of the gold option

    def __post_init__(self):
        n = len(self.base_ids)
        if not (len(self.groups) == len(self.k) == len(self.gold_idx) == n):
            raise ValueError("base_ids, groups, k and gold_idx must have the same length")


def metric_parts(sets: np.ndarray, items: Items) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(num, den) arrays per metric for one procedure's sets."""
    n = sets.shape[0]
    hit = sets[np.arange(n), items.gold_idx].astype(np.float64)
    size = sets.sum(axis=1).astype(np.float64)
    k = np.asarray(items.k, dtype=np.float64)
    one = np.ones(n)
    single = (size == 1).astype(np.float64)
    return {
        "coverage": (hit, one),
        "size": (size, one),
        "rel_size": (size / k, one),
        "empty": ((size == 0).astype(np.float64), one),
        "singleton": (single, one),
        "full": ((size == k).astype(np.float64), one),
        "auto_rate": (single, one),
        "auto_error": (single * (1.0 - hit), single),
    }


def weighted_ratio(weights: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """``weights``: (B, n) -> (B,) ratios; nan where the denominator is zero."""
    top = weights @ num
    bottom = weights @ den
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(bottom > 0, top / bottom, np.nan)


def bootstrap_weights(base_ids: Sequence[Hashable], n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_items) weights: how often each item's base item was drawn."""
    codes, keys = factorize(base_ids)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(keys), size=(n_boot, len(keys)))
    counts = np.zeros((n_boot, len(keys)), dtype=np.float32)
    np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1.0)
    return counts[:, codes]


def evaluate(
    results: Mapping[str, np.ndarray],
    items: Items,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
    metrics: Sequence[str] = METRICS,
) -> list[dict]:
    """Long-form rows: procedure, group (or "all"), metric, estimate, lo, hi.

    Also adds, per procedure, the row ``group="worst", metric="coverage"`` (minimum
    per-group coverage, bootstrapped jointly).
    """
    codes, keys = factorize(items.groups)
    w_boot = bootstrap_weights(items.base_ids, n_boot, seed) if n_boot else None
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    rows: list[dict] = []
    for proc, sets in results.items():
        parts = metric_parts(sets, items)
        group_masks = [(ALL, np.ones(len(codes), dtype=bool))]
        group_masks += [(g, codes == c) for c, g in enumerate(keys)]
        cov_boot = []
        for g, mask in group_masks:
            for m in metrics:
                num, den = parts[m]
                est = weighted_ratio(np.ones((1, int(mask.sum()))), num[mask], den[mask])[0]
                row = {"procedure": proc, "group": g, "metric": m, "estimate": float(est)}
                if w_boot is not None:
                    boot = weighted_ratio(w_boot[:, mask], num[mask], den[mask])
                    row["lo"], row["hi"] = nan_quantiles(boot, lo_q, hi_q)
                    if m == "coverage" and g != ALL:
                        cov_boot.append(boot)
                rows.append(row)
        if "coverage" in metrics:
            per_group = [
                r["estimate"]
                for r in rows
                if r["procedure"] == proc and r["metric"] == "coverage" and r["group"] != ALL
            ]
            row = {
                "procedure": proc,
                "group": "worst",
                "metric": "coverage",
                "estimate": float(min(per_group)),
            }
            if cov_boot:
                row["lo"], row["hi"] = nan_quantiles(np.min(cov_boot, axis=0), lo_q, hi_q)
            rows.append(row)
    return rows


def paired_difference(
    sets_a: np.ndarray,
    sets_b: np.ndarray,
    items: Items,
    metric: str,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> list[dict]:
    """Per group: metric(A) - metric(B) with a paired bootstrap CI."""
    codes, keys = factorize(items.groups)
    w = bootstrap_weights(items.base_ids, n_boot, seed)
    pa, pb = metric_parts(sets_a, items)[metric], metric_parts(sets_b, items)[metric]
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    for c, g in [(None, ALL)] + list(enumerate(keys)):
        mask = np.ones(len(codes), dtype=bool) if c is None else codes == c
        ones = np.ones((1, int(mask.sum())))
        est = (
            weighted_ratio(ones, pa[0][mask], pa[1][mask])
            - weighted_ratio(ones, pb[0][mask], pb[1][mask])
        )[0]
        boot = weighted_ratio(w[:, mask], pa[0][mask], pa[1][mask]) - weighted_ratio(
            w[:, mask], pb[0][mask], pb[1][mask]
        )
        lo, hi = nan_quantiles(boot, lo_q, hi_q)
        rows.append({"group": g, "metric": metric, "difference": float(est), "lo": lo, "hi": hi})
    return rows


def nan_quantiles(values: np.ndarray, lo_q: float, hi_q: float) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(finite, lo_q)), float(np.quantile(finite, hi_q))
