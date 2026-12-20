import json

import numpy as np
import pytest

from cdm.analysis.risk import (
    CELLS,
    CUTOFF,
    FAMILY_SIZE,
    GRID,
    assign,
    evaluate,
    match_threshold,
    upper_error,
)


def panels(cal=200, test=5):
    rows = []
    for split, n in [("fit", 5), ("cal", cal), ("test", test), ("excluded", 1)]:
        for i in range(n):
            base = f"clinc150:{split}:{i}"
            for k, g in CELLS:
                rows.append(
                    {
                        "item_id": f"{base}|K{k}|{g}",
                        "base_id": base,
                        "K": k,
                        "composition": g,
                        "split": split,
                        "gold_idx": 0,
                        "logits": [6.0] + [0.0] * (k - 1),
                    }
                )
    return rows


def test_assignment_is_stable_disjoint_and_unaffected_by_retrieval_misses():
    rows = panels()
    reference = evaluate(rows, "clinc150")
    assert evaluate(rows[::-1], "clinc150") == reference
    assert {k: v["requests"] for k, v in reference["assignment"].items()} == {
        "fit": 5,
        "cal": 200,
        "test": 5,
    }
    for r in rows:
        if r["split"] == "test":
            r["gold_idx"] = None
    changed = evaluate(rows, "clinc150")
    assert changed["calibration_curve"] == reference["calibration_curve"]
    assert changed["assignment"]["test"]["retrieval_misses"] == 5
    for target, v in changed["ltt"].items():
        assert v["threshold"] == reference["ltt"][target]["threshold"] == 0
        assert v["test"]["accepted_retrieval_misses"] == v["test"]["errors"] == 5
        assert v["test"]["risk"] == 1
    assert changed["test_curve"][0]["automation"] == 1
    assert changed["test_curve"][-1]["risk"] is None
    for method, v in changed["singleton_comparison"].items():
        assert (
            v["matched_threshold"] == reference["singleton_comparison"][method]["matched_threshold"]
        )


def test_exact_binomial_test_holds_entire_family_constant():
    assert len(GRID) == 30
    assert FAMILY_SIZE == 480
    assert CUTOFF == 0.05 / 480
    # Zero observed errors can still be insufficient for the 5% goal.
    boundary = int(np.ceil(np.log(CUTOFF) / np.log(0.95)))
    weak = evaluate(panels(boundary - 1), "clinc150")
    strong = evaluate(panels(boundary), "clinc150")
    assert weak["ltt"]["0.05"]["threshold"] is None
    assert weak["ltt"]["0.1"]["threshold"] == 0
    assert strong["ltt"]["0.05"]["threshold"] == 0
    for result, n in [(weak, boundary - 1), (strong, boundary)]:
        v = result["calibration_curve"][0]
        assert v["p_values"]["0.05"] == pytest.approx(0.95**n)
        assert v["risk_upper"] == pytest.approx(1 - CUTOFF ** (1 / n))


def test_absent_gold_counts_as_error_for_ltt_and_is_excluded_only_from_cp_calibration():
    rows = panels(500)
    for r in rows:
        if r["base_id"].startswith("clinc150:cal:") and int(r["base_id"].split(":")[-1]) < 100:
            r["gold_idx"] = None
            r["logits"] = [0] * r["K"]
    out = evaluate(rows, "clinc150")
    first = out["calibration_curve"][0]
    assert first["errors"] == first["accepted_retrieval_misses"] == 100
    assert first["risk"] == 0.2
    assert first["p_values"]["0.1"] > 0.99
    assert out["singleton_comparison"]["lac"]["calibration_hits"] == 400
    assert out["ltt"]["0.05"]["threshold"] == 0.25


def test_no_hits_no_pass_and_empty_conditional_denominators_are_explicit():
    rows = panels()
    for r in rows:
        r["gold_idx"] = None
    result = evaluate(rows, "clinc150")
    assert result["calibration_curve"][-1]["p_values"]["0.1"] == 1
    for target in result["ltt"].values():
        assert target["status"] == "no_passing_threshold" and target["threshold"] is None
        stats = target["test"]
        assert stats["risk"] is None and stats["risk_upper"] is None
        assert stats["accepted"] == stats["errors"] == 0
        assert stats["risk_undefined_reason"] == "no_acceptances"
    for item in result["singleton_comparison"].values():
        assert item["full_set_fallback"] and item["q"] is None
        assert item["test_singleton"]["accepted"] == 0
        assert item["test_matched_max_p"]["accepted"] == 0
    json.dumps(result, allow_nan=False)


def test_matching_uses_whole_tie_groups_and_conservative_distance_tie():
    xs = np.array([0.8, 0.8, 0.9, 0.7])
    assert match_threshold(xs, 0) is None
    assert match_threshold(xs, 2) == 0.9
    assert match_threshold(xs, 3) == 0.8
    assert match_threshold(xs, 4) == 0
    assert upper_error(3, 3, 0.05) == 1
    assert upper_error(0, 0, 0.05) is None


def test_mixed_splits_and_negative_sentinel_and_missing_variant_rejected():
    rows = panels()
    with pytest.raises(ValueError, match="incomplete"):
        assign(rows[1:], "clinc150")
    with pytest.raises(ValueError, match="duplicate"):
        assign(rows + rows[:1], "clinc150")
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="mixed"):
        assign(rows, "clinc150")
    rows[0].update(split="fit", gold_idx=-1)
    with pytest.raises(ValueError, match="invalid gold"):
        assign(rows, "clinc150")
