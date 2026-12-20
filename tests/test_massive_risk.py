"""Synthetic panels only. Never read or score MASSIVE benchmark rows."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import binomtest

from cdm.analysis.massive import MassivePanel

risk = SimpleNamespace(
    **runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "experiments/analyze_massive_risk.py")
    )
)


def synthetic(sizes=None):
    rows, workers = [], {}
    for split, n in (sizes or {"fit": 4, "cal": 100, "risk": 1000, "test": 20}).items():
        for i in range(n):
            key = f"massive:en-US:{split}-{i}"
            workers[key] = "shared" if i % 2 == 0 else f"{split}-{i // 4}"
            cells = risk.CELLS if split in ("fit", "test") else [risk.CELLS[i % 6]]
            for k, g in cells:
                labels = [str(x) for x in range(k)]
                rows.append(
                    {
                        "item_id": f"{key}|K{k}|{g}",
                        "dataset": "massive",
                        "base_id": key,
                        "K": k,
                        "composition": g,
                        "split": split,
                        "gold_idx": 0,
                        "text": key,
                        "options": labels,
                        "ranked_options": labels,
                        "retrieval_scores": list(reversed(range(k))),
                        "gold": "0",
                        "gold_in_list": True,
                        "logits": [6.0] + [0.0] * (k - 1),
                    }
                )
    return rows, workers


def miss(row):
    row.update(gold_idx=None, gold_in_list=False, gold="missing")


def test_ltt_ceiling_and_exact_test_are_fixed_for_all_five_models():
    assert len(risk.GRID) == 30
    assert risk.FAMILY == 300
    assert risk.CUTOFF == 0.05 / 300
    failures = np.arange(1000) < 50
    curve, selected = risk.select(np.ones(1000), failures, failures)
    assert selected == {"0.05": None, "0.1": 0}
    assert curve[0]["p_iid"]["0.1"] == pytest.approx(
        binomtest(50, 1000, 0.1, alternative="less").pvalue
    )
    assert curve[0]["upper_risk_iid"] == pytest.approx(
        binomtest(50, 1000, 0.1, alternative="less")
        .proportion_ci(confidence_level=1 - risk.CUTOFF)
        .high
    )
    assert curve[0]["accepted_misses"] == 50


def test_separate_risk_selection_and_six_list_aggregation_without_test_tuning():
    rows, workers = synthetic()
    ref = risk.evaluate(rows, workers, 30)
    assert ref == risk.evaluate(rows[::-1], workers, 30)
    for r in rows:
        if r["split"] == "test":
            miss(r)
            r["logits"] = [0] * r["K"]
    result = risk.evaluate(rows, workers, 30)
    assert ref["risk_curve"] == result["risk_curve"]
    assert result["worker_overlap"]["test"]["risk"] == 1
    for goal, policy in result["ltt"].items():
        assert policy["threshold"] == ref["ltt"][goal]["threshold"] == 0
        test = policy["test"]
        assert test["lists"] == 6 * test["requests"] == 120
        assert test["accepted_misses"] == test["errors"] == test["accepted"] == 120
        assert test["risk"] == 1
        assert test["workers_absent_from_risk"]["lists"] == 60
        assert test["by_cell"]["tfidf/5"]["lists"] == 20
    for method, v in result["singleton_comparison"].items():
        assert ref["singleton_comparison"][method]["max_p_threshold"] == v["max_p_threshold"]


def test_risk_labels_do_not_enter_conformal_fit_and_omissions_are_explicit():
    rows, workers = synthetic()
    ref = risk.evaluate(rows, workers, 30)
    for r in rows:
        if r["split"] == "risk":
            miss(r)
    out = risk.evaluate(rows, workers, 30)
    assert ref["singleton_comparison"] == out["singleton_comparison"]
    assert out["risk_curve"][0]["errors"] == 1000
    assert out["risk_curve"][-1]["p_iid"]["0.05"] == 1
    for v in out["ltt"].values():
        assert v["status"] == "no_passing_threshold" and v["threshold"] is None
        assert v["test"]["accepted"] == 0 and v["test"]["risk"] is None
        assert v["test"]["fixed_policy_worker_bootstrap"]["risk"]["defined"] == 0
    for r in rows:
        if r["split"] == "cal":
            miss(r)
    no_cal = risk.evaluate(rows, workers, 30)
    for v in no_cal["singleton_comparison"].values():
        assert v["cal_hits"] == 0 and v["q"] is None and v["full_by_default"]
        assert v["test_singleton"]["accepted"] == v["test_matched_max_p"]["accepted"] == 0
    json.dumps(no_cal, allow_nan=False)


def test_pooled_lac_and_aps_share_draws_and_variants_with_main_analysis():
    rows, workers = synthetic()
    panel = MassivePanel.create(rows, workers)
    baseline = panel.analyze(n_boot=3)["raw"]
    result = risk.evaluate(rows, workers, 30)
    for method, v in result["singleton_comparison"].items():
        expected = baseline[f"{method}/pool"]["metrics"]["all"]
        assert v["test_singleton"]["accepted"] == expected["accepted"]
        assert v["test_singleton"]["errors"] == expected["wrong_singleton"]


def test_bootstrap_moves_the_whole_worker_and_incomplete_panels_fail():
    one_worker = risk.cluster_sensitivity(
        np.zeros(12, int), np.arange(12) < 6, np.ones(12, bool), 100
    )
    assert one_worker["automation"]["p025_p975"] == [0.5, 0.5]
    rows, workers = synthetic()
    with pytest.raises(ValueError):
        risk.evaluate(rows[1:], workers, 10)
    with pytest.raises(ValueError):
        risk.evaluate(rows + [next(r for r in rows if r["split"] == "risk")], workers, 10)
