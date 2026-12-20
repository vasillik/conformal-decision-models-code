"""Split conformal prediction for variable-length lists.
{LAC, randomised APS} x {pooled, Mondrian by any grouping}."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from cdm.conformal.arrays import factorize
from cdm.conformal.calibrate import (
    mondrian_thresholds,
    pooled_threshold,
    prediction_sets,
    thresholds_for,
)
from cdm.conformal.scores import Probs, gold_scores, label_scores

POOLED = "__pooled__"


@dataclass
class ConformalResult:
    method: str
    grouping: str
    alpha: float
    sets: np.ndarray  # (n_test, K_max) bool
    q: np.ndarray  # (n_test,) threshold used for each test item
    thresholds: dict[Hashable, float]
    n_cal: dict[Hashable, int]

    @property
    def set_size(self) -> np.ndarray:
        return self.sets.sum(axis=1)


def run_procedure(
    method: str,
    grouping: str,
    alpha: float,
    cal: Probs,
    cal_gold: np.ndarray,
    test: Probs,
    rng: np.random.Generator,
    cal_groups: Sequence[Hashable] | None = None,
    test_groups: Sequence[Hashable] | None = None,
) -> ConformalResult:
    """``grouping`` is "pooled" or "mondrian"; Mondrian needs ``cal_groups``/``test_groups``."""
    cal_s = gold_scores(label_scores(method, cal, rng), cal_gold)
    test_s = label_scores(method, test, rng)
    if grouping == "pooled":
        q_all = pooled_threshold(cal_s, alpha)
        table = {POOLED: q_all}
        n_cal = {POOLED: int(cal_s.size)}
        q = np.full(test.n, q_all)
    elif grouping == "mondrian":
        if cal_groups is None or test_groups is None:
            raise ValueError("Mondrian needs cal_groups and test_groups")
        table = mondrian_thresholds(cal_s, cal_groups, alpha)
        codes, keys = factorize(cal_groups)
        n_cal = {k: int((codes == c).sum()) for c, k in enumerate(keys)}
        q = thresholds_for(test_groups, table)
    else:
        raise ValueError(f"unknown grouping {grouping!r}")
    return ConformalResult(
        method=method,
        grouping=grouping,
        alpha=alpha,
        sets=prediction_sets(test_s, test.mask, q),
        q=q,
        thresholds=table,
        n_cal=n_cal,
    )
