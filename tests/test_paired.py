"""Regression tests for the revised, one-list-per-request analysis."""

from types import SimpleNamespace

import numpy as np
import pytest

from cdm.analysis.paired import Draw, K, Scores, grouping_codes, measure, thresholds


def test_draw_is_disjoint_and_shared_across_budgets():
    d = Draw.sample(87, 30, 2)
    assert len(set(d.calibration // 6)) == 30
    assert len(set(d.test)) == 57
    assert set(d.test).isdisjoint(d.calibration // 6)
    np.testing.assert_array_equal(d.subset(14).calibration, Draw.sample(87, 30, 2).calibration[:14])
    np.testing.assert_array_equal(d.subset(14).test, d.test)
    with pytest.raises(ValueError):
        d.subset(31)


def test_one_assigned_score_and_proxy_group_per_request():
    scores = np.arange(120, dtype=float).reshape(20, 6)
    cal = np.arange(18) * 6
    high = np.zeros_like(scores, dtype=bool)
    high[9:19, 0] = True
    draw = Draw(cal, np.array([18, 19]))
    groups = grouping_codes(high)
    q = thresholds(scores, draw, groups["proxy"], 0.1)
    assert q[18, 0] == 102 and q[19, 0] == 48
    assert np.isinf(q[18, 2:]).all()
    assert thresholds(scores, draw, groups["pool"], 0.1)[0] == 102


def test_padding_excluded_and_zero_singletons_undefined():
    mask = np.tile(np.arange(20) < K[:, None], (3, 1))
    s = Scores.create(np.where(mask, 0.5, np.inf), np.zeros(18, dtype=int), mask)
    r = s.evaluate(Draw.sample(3, 2, 1), np.arange(6), 0.1)
    np.testing.assert_array_equal(r["size"][:6], K)
    assert r["full"][-1] == 1 and np.isnan(r["risk"]).all()


def test_mixture_risk_is_a_ratio_and_misses_partition():
    hit = np.array(
        [[True, False, True, False, False, False], [True, True, False, False, True, False]]
    )
    sizes = np.array([[1, 1, 1, 2, 0, 0], [1, 1, 0, 2, 2, 0]])
    r = measure(hit, sizes)
    assert r["risk"][-1] == pytest.approx(1 / 5)
    np.testing.assert_allclose(1 - r["coverage"], r["empty"] + r["wrong_single"] + r["wrong_multi"])


def test_clef_length_check_retains_failure_reason(monkeypatch):
    pytest.importorskip("torch")
    from cdm.models.torch_adapters import ClefTorchAdapter

    adapter = ClefTorchAdapter.__new__(ClefTorchAdapter)
    adapter.max_tokens = 2
    adapter.encoded = {}
    adapter.head = SimpleNamespace(encode=lambda req: None)
    monkeypatch.setattr("cdm.models.clef.encoded_row", lambda enc: SimpleNamespace(ids=[1, 2, 3]))
    with pytest.raises(ValueError, match="ContextOverflow"):
        adapter.encode(SimpleNamespace(item_id="test"))
    assert not adapter.encoded
