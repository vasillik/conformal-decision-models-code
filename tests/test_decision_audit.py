from itertools import product

import numpy as np
import pytest
from scipy.stats import binom

from cdm.analysis.decision_audit import (
    ErrorModel,
    error_features,
    gate_grid,
    paired_cost,
    strata,
    switch_bounds,
    switch_cost,
    thresholds,
)


def test_paired_cost_identity_and_envelope():
    for pattern in product(range(8), repeat=3):
        v = np.array(pattern)
        old, new, wrong = (v & mask != 0 for mask in (1, 2, 4))
        r = paired_cost(old, new, wrong, 0.05)
        if not r["changed"]:
            assert not r["passes"]
            continue
        for c in (0.1, 0.25, 0.5, 0.75, 1):
            delta = ((new.astype(int) - old) * (wrong.astype(int) - c)).sum()
            a = r["changed"]
            exact = switch_cost(r["harmful"] / a, r["added"] / a, c)
            assert a * exact == pytest.approx(delta)
            p = r["added_upper"] if c <= 0.5 else r["added_lower"]
            assert switch_cost(r["harm_upper"], p, c) >= exact - 1e-14


def test_finite_sample_confidence_all_binomial_outcomes():
    assert switch_bounds(0, 0, 0, 0.05) == (1, 0, 1)
    for n in (1, 4, 19, 50):
        values = np.arange(n + 1)
        b, lo, hi = np.array([switch_bounds(n, i, i, 0.05) for i in values]).T
        for rate in np.linspace(0, 1, 101):
            weight = binom.pmf(values, n, rate)
            assert weight[b < rate].sum() <= 0.025 + 1e-12
            assert weight[(lo > rate) | (hi < rate)].sum() <= 0.025 + 1e-12


def test_all_additions_need_enough_observations():
    for n in (79, 80):
        before = np.zeros(n, dtype=bool)
        r = paired_cost(before, ~before, before, 0.05 / 108)
        assert r["passes"] == (n == 80)


def test_error_model_uses_only_fit():
    x = np.arange(12.0).reshape(6, 2)
    y = np.array([0, 0, 1, 1, 0, 1], bool)
    fit = np.arange(4)
    model = ErrorModel.train(x[fit], y[fit])
    q = model.predict(x)
    assert np.all(np.diff(q) > 0)
    x[4:] = -100
    y[4:] = ~y[4:]
    second = ErrorModel.train(x[fit], y[fit])
    np.testing.assert_array_equal(second.predict(x[fit]), q[fit])
    assert np.isfinite(ErrorModel.train(x, np.ones(6, bool)).predict(x)).all()
    with pytest.raises(ValueError):
        ErrorModel.train(x, np.ones(2, bool))


def test_feature_values_with_padding_and_separate_medians():
    p = np.array([[0.9, 0.1, 0], [0.5, 0.4, 0.1], [0.7, 0.3, 0], [0.4, 0.4, 0.2]])
    k = np.array([2, 3, 2, 3])
    top = np.array([[0.8, 0.4], [0.9, 0.4], [0.5, 0.1], [0.75, 0.65]])
    conf, full = error_features(p, k, top, np.array([1, 1, 0, 0]))
    assert np.isfinite(conf).all() and np.isfinite(full).all()
    np.testing.assert_allclose(full[:, 6], [0.4, 0.5, 0.4, 0.1])
    idx = strata(np.array([0.1, 0.2, 0.3, 0.2]), k, np.arange(2))
    np.testing.assert_array_equal(idx, [4, 6, 5, 6])


def test_hit_only_quantile_and_full_unseen():
    gold = np.r_[np.arange(9) / 10, np.inf, np.inf, 0.2]
    groups = np.r_[np.zeros(11, int), 1]
    cut, _ = thresholds(gold, groups, np.arange(10), np.array([10, 11]))
    np.testing.assert_array_equal(cut, [0.8, np.inf])


def test_gate_rejects_all_if_no_evidence_and_never_uses_test_labels():
    values = np.arange(120) / 120
    fit = np.arange(10)
    audit = np.arange(10, 110)
    yes = np.ones(120, bool)
    rejected, k, _ = gate_grid(values, yes, fit, audit, yes, 0.1, 0.05)
    assert k == 0 and not rejected.any()
    accepted, k, _ = gate_grid(values, yes, fit, audit, ~yes, 0.1, 0.05)
    assert k == 10 and accepted.all()
    wrong = ~yes
    wrong[110:] = True
    accepted2, k, _ = gate_grid(values, yes, fit, audit, wrong, 0.1, 0.05)
    np.testing.assert_array_equal(accepted2, accepted)
    none, k, _ = gate_grid(values, ~yes, fit, audit, wrong, 0.1, 0.05)
    assert k == 0 and not none.any()
