"""Synthetic checks of the held-out protocol, including shared worker multiplicities."""

import json
from collections import Counter

import numpy as np
import pytest

from cdm.analysis.massive import CELLS, MassivePanel, paired_samples, primary_result, validate_rows


def example():
    rows, workers = [], {}
    rng = np.random.default_rng(59)
    for role, n in {"fit": 7, "cal": 180, "risk": 12, "test": 24}.items():
        for i in range(n):
            base = f"massive:en-US:{role}_{i}"
            workers[base] = str(i % 13)
            cells = sorted(CELLS)
            if role in ("cal", "risk"):
                cells = [cells[(i // 2) % len(cells)]]
            for k, g in cells:
                found = i % 5 != 0
                opts = [f"x{a}" for a in range(k)]
                if found:
                    opts[-1] = "correct"
                rows.append(
                    dict(
                        item_id=f"{base}|K{k}|{g}",
                        base_id=base,
                        dataset="massive",
                        text=f"request {base}",
                        split=role,
                        composition=g,
                        K=k,
                        gold="correct",
                        gold_in_list=found,
                        gold_idx=k - 1 if found else None,
                        options=opts,
                        ranked_options=opts,
                        retrieval_scores=[1 + (i % 2)] + [0.1] * (k - 1),
                        logits=[0.0] * (k - 1) + [float(rng.uniform(3, 8))],
                    )
                )
    return rows, workers


@pytest.mark.parametrize("issue", ["negative", "missing", "split", "worker", "extra_cal"])
def test_assignment_guard(issue):
    rows, workers = example()
    if issue == "negative":
        rows[0]["gold_idx"] = -1
    elif issue == "missing":
        rows.pop()
    elif issue == "split":
        rows[-1]["split"] = "fit"
    elif issue == "worker":
        workers.pop(rows[-1]["base_id"])
    else:
        cal = next(r for r in rows if r["split"] == "cal")
        rows.append(dict(cal, item_id="another"))
    with pytest.raises(ValueError):
        validate_rows(rows, workers)


def test_one_worker_weight_for_all_rows():
    # A and B span cal and test. Both A test requests have two variants.
    workers = np.array(list("AAAB") + list("AAAABBCC"))
    cal = np.arange(4)
    test = np.arange(4, 12).reshape(4, 2)
    draws = paired_samples(cal, test, workers, 50, "worker")
    for c, t in draws:
        a, b = Counter(c), Counter(t.ravel())
        assert a[0] == a[1] == a[2] == b[4] == b[5] == b[6] == b[7]
        assert a[3] == b[8] == b[9]
        assert b[10] == b[11]
        assert a[0] + a[3] + b[10] == 3


def test_point_estimates_match_empirical_metrics_and_null_misses():
    rows, workers = example()
    panel = MassivePanel.create(rows, workers)
    result = panel.analyze(25)
    json.dumps(result, allow_nan=False)
    assert result["design"]["cal_requests"] == 180
    assert result["design"]["test_requests"] == 24
    assert result["design"]["shared_workers"] == 13
    assert result["raw"]["top1"]["all"]["accepted_without_gold"] == 30
    for method in ("lac", "aps"):
        for rule in panel.groups:
            scores = result["raw"][f"{method}/{rule}"]
            assert sum(t["assigned"] for t in scores["thresholds"].values()) == 180
            assert sum(t["retrieved"] for t in scores["thresholds"].values()) == 144
            for m in scores["metrics"].values():
                assert m["n"] == m["empty"] + m["wrong_singleton"] + m["wrong_multi"] + m["covered"]
                assert m["coverage"] == pytest.approx(m["recall"] * m["coverage_if_retrieved"])
    for unit in ("worker", "request"):
        summary = result["K20"][unit]
        for rule in ("pool", "K_gap"):
            group = result["raw"][f"lac/{rule}"]["metrics"]
            estimates = summary[rule]
            for key in ("coverage", "coverage_if_retrieved", "selective_risk", "automation"):
                assert estimates[key]["estimate"] == pytest.approx(group["K20"][key])
            gap = (
                group["K20/high"]["coverage_if_retrieved"]
                - group["K20/low"]["coverage_if_retrieved"]
            )
            assert estimates["high_minus_low_if_retrieved"]["estimate"] == pytest.approx(gap)
        delta = summary["K_gap"]["coverage"]["estimate"] - summary["pool"]["coverage"]["estimate"]
        assert summary["K_gap_minus_pool"]["coverage"]["estimate"] == pytest.approx(delta)


def test_risk_scores_never_enter_set_calibration_or_test():
    rows, workers = example()
    a = MassivePanel.create(rows, workers).analyze(4)
    for r in rows:
        if r["split"] == "risk":
            r["logits"] = [0.0] * r["K"]
    b = MassivePanel.create(rows[::-1], workers).analyze(4)
    assert a == b


def test_undefined_groups_and_empty_calibration_do_not_count_as_correct():
    rows, workers = example()
    for r in rows:
        if r["split"] in ("cal", "test") and r["gold_in_list"]:
            r["gold_idx"] = None
            r["gold_in_list"] = False
            r["options"][-1] = "absent"
    out = MassivePanel.create(rows, workers).analyze(4)
    json.dumps(out, allow_nan=False)
    m = out["raw"]["lac/pool"]["metrics"]["all"]
    assert m["n"] == m["full"] and m["coverage"] == 0 and m["coverage_if_retrieved"] is None
    assert out["K20"]["worker"]["pool"]["high_minus_low_if_retrieved"]["ci97_5"] is None


def test_confirmatory_decision_uses_strict_cluster_lower_bound():
    fx = dict(defined=2000, estimate=0.08, ci95=[0.05, 0.10], ci97_5=[0.03, 0.12])
    res = dict(replicates=2000, worker={"pool": {"high_minus_low_if_retrieved": fx}})
    assert primary_result("clef", res)["status"] == "not_confirmed"
    fx["ci97_5"][0] = 0.031
    assert primary_result("qwen3.8-27b", res)["status"] == "confirmed"
    assert primary_result("kev-27b", res)["status"] == "descriptive"
    fx["defined"] = 0
    assert primary_result("clef", res)["status"] == "insufficient_or_undefined"
