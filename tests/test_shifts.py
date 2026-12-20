"""Finite-sample ranks, unseen support and paired split checks on synthetic panels."""

import numpy as np
import pytest

from cdm.analysis.paired import Draw, K, Scores
from cdm.analysis.shifts import (
    cell_metrics,
    hierarchical_threshold,
    rules,
    summarize,
    weighted_thresholds,
)
from cdm.conformal.calibrate import conformal_quantile


@pytest.mark.parametrize("n", [0, 8, 9, 29, 100])
def test_equal_weights_match_split_cp(n):
    s = np.arange(n, dtype=float)[::-1]
    result = weighted_thresholds(s, np.ones(n, int), np.ones(3, int), 0.1)
    np.testing.assert_array_equal(result, conformal_quantile(s, 0.1))


def test_weighted_threshold_accounts_for_query_mass_and_ties():
    scores = np.array([3, 1, 2, 1])
    cal = np.array([1, 3, 2, 3])
    test = np.array([1, 3, 9, 10])
    q = weighted_thresholds(scores, cal, test, 0.5)
    np.testing.assert_array_equal(q, [1, 1, 3, np.inf])
    np.testing.assert_array_equal(weighted_thresholds(scores, 3 * cal, 3 * test, 0.5), q)
    with pytest.raises(ValueError):
        weighted_thresholds(scores, cal, np.array([0]), 0.5)


def test_hcp_uses_whole_request_mass():
    scores = np.arange(1, 9001).reshape(1500, 6)
    assert hierarchical_threshold(scores, 0.1) == 8106
    assert conformal_quantile(scores.ravel(), 0.1) == 8101
    assert np.isinf(hierarchical_threshold(scores[:8], 0.1))
    shuffled = np.random.default_rng(42).permuted(scores, axis=1)
    assert hierarchical_threshold(shuffled, 0.1) == 8106


def test_holdout_and_source_only_quantiles_exclude_target_scores():
    draw = Draw.sample(80, 60, 2)
    s = np.tile(np.arange(6), (80, 1))
    q = rules(s, draw, 2, 0.1)
    np.testing.assert_array_equal(q["swap"], [1, 0, 3, 2, 5, 4])
    np.testing.assert_array_equal(q["matched"], np.arange(6))
    for k in (5, 10, 20):
        modified = s.copy()
        modified[:, K == k] = 100
        np.testing.assert_array_equal(
            rules(modified, draw, 2, 0.1)["unseen_pool"][K == k],
            q["unseen_pool"][K == k],
        )
    s[draw.test] = -100
    for key, values in rules(s, draw, 2, 0.1).items():
        np.testing.assert_array_equal(values, q[key])


def test_trivial_unseen_group_returns_all_real_labels():
    mask = np.tile(np.arange(20) < K[:, None], (40, 1))
    s = Scores.create(np.where(mask, 0.5, np.inf), np.zeros(240, dtype=int), mask)
    draw = Draw.sample(40, 25, 0)
    full = cell_metrics(s, draw, 0, 0.1)["unseen_mondrian_k"]
    stats = summarize(full[None], K == 10)
    assert stats["size"] == 10 and stats["full"] == stats["coverage"] == 1
    assert stats["risk"] is None and stats["risk_defined"] == 0


def test_correct_mixture_denominator_before_averaging_splits():
    # Metric order: coverage, size, empty, singleton, wrong singleton, full.
    panel = np.array(
        [[[1, 1, 0, 1, 0, 0], [0.5, 1.5, 0, 0.5, 0.5, 0]], [[1, 2, 0, 0, 0, 0], [1, 2, 0, 0, 0, 0]]]
    )
    stats = summarize(panel, np.array([3, 1]))
    assert stats["risk"] == pytest.approx(0.5 / 3.5)
    assert stats["risk_defined"] == 1 and stats["coverage"] == 0.9375
