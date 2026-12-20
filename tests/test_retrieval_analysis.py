"""Regression cases for nullable labels, score alignment and paired inference."""

import json

import numpy as np
import pyarrow as pa
import pytest

from cdm.analysis import retrieval
from cdm.analysis.retrieval import (
    GENERATORS,
    KS,
    Panel,
    load_scored,
    metrics,
    validate_rows,
)


def records(n_cal=100):
    rows = []
    rng = np.random.default_rng(42)
    splits = ["excluded"] + ["fit"] * 4 + ["cal"] * n_cal + ["test"] * 10
    for i, split in enumerate(splits):
        base = f"clinc150:{i}"
        for k in KS:
            for g in GENERATORS:
                # A BGE retrieval failure always has its highest logit at the
                # last position. Treating a miss as a Python index -1 would
                # incorrectly mark this as a hit.
                hit = g == "tfidf" or i % 2 == 0
                opts = [f"option{j}" for j in range(k)]
                if hit:
                    opts[-1] = "correct"
                rows.append(
                    dict(
                        item_id=f"{base}|K{k}|{g}",
                        base_id=base,
                        dataset="clinc150",
                        K=k,
                        composition=g,
                        split=split,
                        text=f"request{i}",
                        options=opts,
                        ranked_options=opts,
                        retrieval_scores=[1 + (i % 3) * 0.1] + [0.0] * (k - 1),
                        gold="correct",
                        gold_idx=k - 1 if hit else None,
                        gold_in_list=hit,
                        logits=[0.0] * (k - 1) + [float(rng.uniform(3.0, 7.0))],
                    )
                )
    return rows


@pytest.mark.parametrize("generator,width", [("both", 6), ("bge", 3), ("tfidf", 3)])
def test_assignment_is_paired_and_uses_only_fit_for_gap(generator, width):
    rows = records()
    p = Panel.create(rows, "clinc150", generator)
    assert len({p.rows[i]["base_id"] for i in p.cal}) == len(p.cal) == 100
    assert len(p.test) == 10 * width
    assert len(p.fit) == 4 * width
    assert not any(r["split"] == "excluded" for r in p.rows)
    expected_ids = p.design()["cal_assignment"]
    for row in rows:
        if row["split"] == "test":
            row["retrieval_scores"][0] = 100.0
    q = Panel.create(rows[::-1], "clinc150", generator)
    assert q.design()["cal_assignment"] == expected_ids
    assert p.gap_medians == q.gap_medians


@pytest.mark.parametrize("error", ["negative", "omitted", "flag", "split", "duplicate", "missing"])
def test_rejects_malformed_input(error):
    rows = records(9)
    if error == "negative":
        next(r for r in rows if not r["gold_in_list"])["gold_idx"] = -1
    elif error == "omitted":
        rows[0]["gold_idx"] = None
    elif error == "flag":
        rows[0]["gold_in_list"] = False
    elif error == "split":
        rows[0]["split"] = "test"
    elif error == "duplicate":
        rows.append(rows[0])
    else:
        rows.pop()
    with pytest.raises(ValueError):
        Panel.create(rows, "clinc150")


def test_lac_and_aps_metrics_include_misses_and_calibrate_on_hits_only():
    panel = Panel.create(records(), "clinc150")
    result = panel.analyze(30)
    json.dumps(result, allow_nan=False)
    assert result["design"]["cal_retrieved"] < 100
    for temperature in ("raw", "fit"):
        report = result[temperature]
        assert report["top1"]["all"]["coverage"] == 0.75
        assert report["top1"]["all"]["wrong_singleton"] == 15
        assert report["top1"]["all"]["accepted_without_gold"] == 15
        assert report["top1"]["all"]["selective_risk"] == 0.25
        assert report["probability_quality_if_retrieved"]["n"] == 45
        for method in ("lac", "aps"):
            for name in ("pool", "K", "generator", "joint", "K_gap"):
                res = report[f"{method}/{name}"]
                assert sum(x["assigned"] for x in res["thresholds"].values()) == 100
                assert (
                    sum(x["retrieved"] for x in res["thresholds"].values())
                    == result["design"]["cal_retrieved"]
                )
                for m in res["metrics"].values():
                    assert (
                        m["n"] - m["covered"]
                        == m["empty"] + m["wrong_multi"] + m["wrong_singleton"]
                    )
                    assert m["coverage"] == pytest.approx(m["recall"] * m["coverage_if_retrieved"])
                    assert m["wrong_singleton"] >= m["accepted_without_gold"]
        assert report["lac/pool"]["nonempty"]["all"]["empty"] == 0
    for key in ("coverage", "coverage_if_retrieved", "automation", "selective_risk"):
        a, b = [result["raw"][f"lac/{rule}"]["metrics"]["K20"][key] for rule in ("pool", "K_gap")]
        assert result["K20_gap_minus_pool"][key]["estimate"] == pytest.approx(b - a)


def test_absent_gold_stays_absent_at_infinite_threshold_and_when_routing():
    panel = Panel.create(records(4), "clinc150")
    out = panel.analyze(3)
    json.dumps(out, allow_nan=False)
    for method in ("lac", "aps"):
        r = out["raw"][f"{method}/pool"]
        assert r["thresholds"]["all"]["full_by_default"]
        assert r["thresholds"]["all"]["threshold"] is None
        m = r["metrics"]["all"]
        assert m["full"] == m["n"] and m["coverage"] == m["recall"] == 0.75
        assert m["selective_risk"] is None and m["coverage_if_retrieved"] == 1
    values = metrics(np.zeros((2, 2), dtype=bool), np.eye(2, dtype=bool), np.array([2, 2]))
    assert values["coverage"] == 0
    assert values["selective_risk"] == 1
    assert values["coverage_if_retrieved"] is None


def test_strict_logit_join_rejects_skips_and_option_reordering(monkeypatch, tmp_path):
    rows = records(3)
    validate_rows(rows)
    meta = {"model": "demo", "dataset": "retrieval_v1", "hf_revision": "rev", "prompt": "v1"}
    manifest = {**meta, "n_rows": len(rows), "input_sha256": "same"}
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    predictions = [{**r, **meta, "option_ids": r["options"]} for r in rows[::-1]]
    monkeypatch.setattr(retrieval, "request_digest", lambda rows: "same")
    monkeypatch.setattr(retrieval, "load_logits", lambda run: pa.Table.from_pylist(predictions))
    assert load_scored(rows, tmp_path, "demo") == rows
    predictions[-1]["option_ids"] = predictions[-1]["option_ids"][::-1]
    with pytest.raises(ValueError, match="mismatched"):
        load_scored(rows, tmp_path, "demo")
    predictions.pop()
    with pytest.raises(ValueError, match="unmatched IDs"):
        load_scored(rows, tmp_path, "demo")
    predictions.append(predictions[0])
    with pytest.raises(ValueError, match="duplicate logit"):
        load_scored(rows, tmp_path, "demo")
