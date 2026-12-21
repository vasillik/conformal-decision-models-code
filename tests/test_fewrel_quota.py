"""Regression checks for the within-retriever quota sensitivity analysis."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def quota(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import fewrel_quota

    return fewrel_quota


def test_quota_respects_partial_last_multiplicity(quota):
    order = np.array([3, 0, 1, 2])
    wrong = np.array([True, True, False, False])
    weights = np.array([[2, 0, 0], [1, 1, 1], [1, 1, 3], [0, 2, 0]])
    for n in range(5):
        cutoffs = np.array([n, 4 - n, n])
        expected = [
            wrong[np.repeat(order, weights[order, col])[:k]].sum()
            for col, k in enumerate(cutoffs)
        ]
        observed = quota.selected_errors(order, weights, wrong, cutoffs)
        np.testing.assert_array_equal(observed, expected)


def test_separate_quotas_use_original_row_positions(quota):
    wrong = np.array([True, False, False, True])
    weights = np.array([[1, 2], [1, 2], [1, 0], [1, 0]])
    required = np.array([1, 1])
    first = quota.selected_errors(np.array([2, 0]), weights, wrong, required)
    second = quota.selected_errors(np.array([3, 1]), weights, wrong, required)
    np.testing.assert_array_equal(first, [0, 1])
    np.testing.assert_array_equal(second, [1, 0])


def test_unsatisfiable_quota_fails_closed(quota):
    with pytest.raises(ValueError, match="quota"):
        quota.selected_errors(np.array([0]), np.ones((1, 2)), np.array([True]), np.array([1, 2]))
