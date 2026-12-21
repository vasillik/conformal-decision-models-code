"""FewRel assignment, paired calibration, routing and frozen shard contracts."""

import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from scipy.stats import binomtest

from cdm.analysis.fewrel import (
    CELLS,
    RISK_FAMILY,
    SEED,
    TASK,
    FewRelPanel,
    assigned_cell,
    bootstrap_rule,
    file_hash,
    load_scored,
    paired_weights,
    primary_result,
    request_digest,
    resampled_thresholds,
    score_matrices,
    validate_rows,
)
from cdm.conformal.calibrate import conformal_quantile, prediction_sets
from cdm.conformal.scores import Probs
from cdm.data.retrieval import RankedList
from cdm.infer.torch_runner import (
    RunConfig,
    chunks_of,
    score_chunks_torch,
    token_batch_digest,
)
from cdm.models.kev import EncodedRow
from cdm.models.request import requests_from_rows


def inputs():
    rng = np.random.default_rng(42)
    rows = []
    for role, size in {"fit": 16, "cal": 180, "risk": 50, "test": 52}.items():
        for i in range(size):
            base = f"fewrel:{role}_{i}"
            label = f"fewrel:P{i % 4}"
            cells = CELLS if role in ("fit", "test") else (assigned_cell(base),)
            for k, source in cells:
                found = (i + (source == "bge")) % 5 != 0
                opts = [f"x{j}" for j in range(20)]
                if found:
                    opts[0] = label
                rank = RankedList(opts, [1.0 + i % 2] + [0.1] * 19)
                listed = rank.present(base, k, SEED)
                idx = listed["options"].index(label) if found else None
                logits = rng.normal(size=k)
                if found:
                    logits[idx] += rng.uniform(1, 7)
                rows.append(
                    dict(
                        item_id=f"{base}|K{k}|{source}",
                        base_id=base,
                        dataset="fewrel",
                        text=f"sentence {base}",
                        split=role,
                        composition=source,
                        K=k,
                        gold=label,
                        gold_in_list=found,
                        gold_idx=idx,
                        **listed,
                        logits=logits.tolist(),
                    )
                )
    return rows


@pytest.fixture(scope="module")
def result():
    return FewRelPanel.create(inputs()).analyze(15)


def test_one_assignment_before_hits_and_full_test_panels():
    rows = inputs()
    panel = FewRelPanel.create(rows)
    assert (len(panel.fit), len(panel.cal), len(panel.risk), len(panel.test)) == (96, 180, 50, 312)
    assert len({panel.rows[i]["base_id"] for i in panel.cal}) == 180
    assert panel.design()["cal_retrieved"] < 180
    assert "cal_assignment" not in panel.design()
    with pytest.raises(ValueError, match="invalid role"):
        validate_rows(rows[1:])
    cal = next(r for r in rows if r["split"] == "cal")
    cal["composition"] = "tfidf" if cal["composition"] == "bge" else "bge"
    with pytest.raises(ValueError, match="list assignments"):
        validate_rows(rows)


def test_permutations_and_nested_prefixes_are_checked():
    rows = inputs()
    x = rows[0]
    x["retrieval_scores"][0] = 9.0
    with pytest.raises(ValueError, match="prefix"):
        validate_rows(rows)
    rows = inputs()
    with pytest.raises(ValueError, match="class counts"):
        validate_rows(rows, {y for r in rows for y in [*r["options"], r["gold"]]})
    next(r for r in rows if r["gold_in_list"])["gold_idx"] = None
    with pytest.raises(ValueError, match="gold index"):
        validate_rows(rows)


def test_bootstrap_retains_each_relation_and_pair():
    panel = FewRelPanel.create(inputs())
    a, b = paired_weights(panel, 13)
    cal = panel.relations[panel.cal]
    test = panel.relations[panel.test[panel.k[panel.test] == 20]].reshape(-1, 2)
    assert np.array_equal(test[:, 0], test[:, 1])
    assert b.shape == (52, 14)
    for cls in np.unique(cal):
        np.testing.assert_array_equal(a[cal == cls].sum(axis=0), 45)
        np.testing.assert_array_equal(b[test[:, 0] == cls].sum(axis=0), 13)
    assert (a[:, 0] == 1).all() and (b[:, 0] == 1).all()
    assert a.max() > 1 and b.max() > 1
    x, y = paired_weights(panel, 13, True)
    for cls in np.unique(cal):
        draws = np.unique(np.vstack([x[cal == cls], y[test[:, 0] == cls]]), axis=0)
        assert draws.shape == (1, 14)


def test_weighted_quantile_repeats_request_scores_before_calibrating():
    values = np.array([0.1, 0.2, 0.3, 0.3])
    weights = np.array([[0, 10, 7, 9], [0, 2, 1, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
    actual = resampled_thresholds(values, weights)
    expected = [conformal_quantile(np.repeat(values, w), 0.1) for w in weights.T]
    np.testing.assert_array_equal(actual, expected)
    assert np.isinf(actual[0])


@pytest.mark.parametrize("method", ["lac", "aps", "raps"])
def test_resampled_recalibration_matches_explicit_request_drawing(method):
    panel = FewRelPanel.create(inputs())
    p = Probs.from_logits([r["logits"] for r in panel.rows])
    scores = score_matrices(p)[method]
    weights = paired_weights(panel, 7)
    a, b = weights
    test = panel.test[panel.k[panel.test] == 20].reshape(-1, 2)
    for rule in ("pool", "K", "K_gap"):
        observed = bootstrap_rule(panel, scores, rule, weights)
        groups = panel.groups[rule]
        for j in range(a.shape[1]):
            cal = np.repeat(panel.cal, a[:, j])
            ids = np.repeat(test, b[:, j], axis=0).ravel()
            old_labels = groups[cal]
            q = np.full(len(ids), np.inf)
            for group in np.unique(groups[ids]):
                bins = cal[old_labels == group]
                q[groups[ids] == group] = conformal_quantile(scores[bins][panel.truth[bins]], 0.1)
            mask = prediction_sets(scores[ids], p.mask[ids], q)
            covered = (panel.truth[ids] & mask).any(axis=1)
            single = mask.sum(axis=1) == 1
            for scope in ("both", "tfidf", "bge"):
                keep = (
                    np.ones(len(ids), bool)
                    if scope == "both"
                    else panel.groups["generator"][ids] == scope
                )
                hits = keep & panel.truth[ids].any(axis=1)
                hi = hits & panel.high[ids]
                lo = hits & ~panel.high[ids]
                raw = observed[scope]
                assert raw["coverage"][j] == pytest.approx(covered[keep].mean())
                assert raw["automation"][j] == pytest.approx(single[keep].mean())
                if hi.any() and lo.any():
                    gap = covered[hi].mean() - covered[lo].mean()
                    assert raw["high_minus_low_if_retrieved"][j] == pytest.approx(gap)
                if (keep & single).any():
                    assert raw["selective_risk"][j] == pytest.approx(
                        (~covered)[keep & single].mean()
                    )


def test_calibration_and_routing_agree_with_counts(result):
    for method in ("lac", "aps", "raps"):
        for rule in ("pool", "K", "K_gap"):
            values = result["raw"][f"{method}/{rule}"]
            for scope in ("both", "tfidf", "bge"):
                s = "K20" if scope == "both" else f"K20/{scope}"
                ref = values["metrics"][s]
                assert ref["coverage"] == pytest.approx(
                    ref["recall"] * ref["coverage_if_retrieved"]
                )
                assert (
                    ref["n"]
                    == ref["covered"] + ref["empty"] + ref["wrong_singleton"] + ref["wrong_multi"]
                )
                summary = result["K20"][method][scope][rule]
                for key in [
                    "recall",
                    "automation",
                    "coverage",
                    "coverage_if_retrieved",
                    "selective_risk",
                ]:
                    assert summary[key]["estimate"] == pytest.approx(ref[key])
        delta = result["transitions"][method]["K_gap_minus_pool"]["K20"]
        before = result["raw"][method + "/pool"]["metrics"]["K20"]
        after = result["raw"][method + "/K_gap"]["metrics"]["K20"]
        assert delta["delta"]["wrong"] == after["wrong_singleton"] - before["wrong_singleton"]
        assert delta["delta"]["total"] == after["accepted"] - before["accepted"]
        for key in ("added", "removed"):
            for count in ("total", "correct", "wrong", "misses"):
                assert (
                    delta[key][count] == delta[key + "_empty"][count] + delta[key + "_multi"][count]
                )
    parts = result["attribution"]["K20/difference"]
    assert parts["covered"] == pytest.approx(
        parts["top1"] + parts["empty_correct"] + parts["rescued"]
    )
    assert parts["covered"] == pytest.approx(
        result["K20"]["lac"]["both"]["pool"]["high_minus_low_if_retrieved"]["estimate"]
    )
    for method in ("lac", "aps", "raps"):
        item = result["ranking"][method]
        for ranker in ("max_p", "lr_signed"):
            n = item["K_gap"]["both"]["accepted"]
            assert item["shared"][ranker]["both"]["accepted"] == n
            for source in ("tfidf", "bge"):
                rec = item["per_retriever"][ranker][source]
                assert rec["accepted"] == item["K_gap"][source]["accepted"]
                assert rec["accepted_misses"] <= rec["wrong"] <= rec["accepted"]
    data = json.dumps(result, allow_nan=False)
    assert "fewrel:" not in data and "sentence " not in data


def test_audit_fixed_family_and_no_test_leakage(result):
    audit = result["risk"]
    assert audit["family_size"] == RISK_FAMILY == 360
    assert audit["cutoff"] == 0.05 / 360
    assert len(audit["curve"]) == 30
    for row in audit["curve"]:
        assert row["n"] == 50
        for goal, value in row["p_iid"].items():
            assert value == pytest.approx(
                binomtest(row["wrong"], row["accepted"], float(goal), alternative="less").pvalue
                if row["accepted"]
                else 1.0
            )
    rows = inputs()
    for r in rows:
        if r["split"] == "test":
            r["logits"] = [0.0] * r["K"]
    changed = FewRelPanel.create(rows).analyze(1)
    assert changed["risk"]["curve"] == audit["curve"]
    assert changed["ranking"]["fit"] == result["ranking"]["fit"]
    for key in ("lac/pool", "aps/K", "raps/K_gap"):
        assert changed["raw"][key]["thresholds"] == result["raw"][key]["thresholds"]


def test_risk_scores_never_enter_bootstrap_or_ranking(result):
    rows = inputs()
    for r in rows:
        if r["split"] == "risk":
            r["logits"] = [0.0] * r["K"]
    other = FewRelPanel.create(rows[::-1]).analyze(15)
    for key in result:
        if key != "risk":
            assert result[key] == other[key]
    assert result["risk"]["curve"] != other["risk"]["curve"]


def test_all_misses_undefined_and_ties():
    rows = inputs()
    for r in rows:
        if r["gold_in_list"]:
            r["options"][r["gold_idx"]] = "absent"
            r["ranked_options"][0] = "absent"
            r.update(gold_in_list=False, gold_idx=None)
        r["logits"] = [0.0] * r["K"]
    result = FewRelPanel.create(rows).analyze(4)
    for method in ("lac", "aps", "raps"):
        m = result["raw"][method + "/pool"]["metrics"]["all"]
        assert m["n"] == m["full"] and m["coverage"] == 0 and m["selective_risk"] is None
        assert m["coverage_if_retrieved"] is None
    gap = result["K20"]["lac"]["both"]["pool"]["high_minus_low_if_retrieved"]
    assert gap["defined"] == 0 and gap["ci97_5"] is None
    assert result["risk"]["selected"]["0.1"]["threshold"] is None
    assert result["risk"]["selected"]["0.1"]["test"]["all"]["selective_risk"] is None
    json.dumps(result, allow_nan=False)


def test_primary_margin_and_family():
    gap = {"defined": 2000, "ci97_5": [0.03, 0.12], "estimate": 0.07}
    summary = {"replicates": 2000, "lac": {"both": {"pool": {"high_minus_low_if_retrieved": gap}}}}
    assert primary_result("clef", summary)["status"] == "not_confirmed"
    gap["ci97_5"][0] = 0.031
    assert primary_result("qwen3.8-27b", summary)["status"] == "confirmed"
    assert primary_result("laya-421m", summary)["status"] == "descriptive"
    gap["defined"] = 1999
    assert primary_result("clef", summary)["status"] == "insufficient_or_undefined"
    summary["replicates"] = 1999
    assert primary_result("clef", summary)["status"] == "descriptive"


def frozen_run(tmp_path):
    class StubAdapter:
        def encode(self, q):
            assert q.gold_idx is None
            return EncodedRow(ids=[1, 2, 3], decide=0, opts=[])

        def score(self, encs, reqs, budget):
            return [np.arange(len(q.options)) for q in reqs]

    rows = inputs()[:19]
    model = {"name": "laya-421m", "family": "laya", "revision": "rev", "hub_id": "test"}
    keys = sorted({y for r in rows for y in r["options"]})
    labels = {"ids": keys, "labels": [f"label-{k}" for k in keys]}
    display = dict(zip(keys, labels["labels"], strict=True))
    req = {q.item_id: q for q in requests_from_rows(rows, display, "instruction")}
    digest = request_digest(rows, labels, "instruction")
    token = hashlib.sha256(np.asarray([1, 2, 3], dtype="<u4").tobytes()).hexdigest()
    batches = [token_batch_digest([token] * len(chunk)) for chunk in chunks_of(rows, 7)]
    guard = dict(rows=len(rows), chunk_size=7, input_sha256=digest, models={"laya-421m": batches})
    cfg = RunConfig(model, TASK, chunk_size=7, out_dir=tmp_path, token_batches=tuple(batches))
    provenance = dict(
        model="laya-421m",
        family="laya",
        hf_id="test",
        hf_revision="rev",
        backend="torch-cpu",
        backend_version="test",
        code_commit="fixture",
        precision="fp32",
        temperature_shipped=None,
        prompt="laya-en-choice-h384-v1",
    )
    score_chunks_torch(cfg, rows, req, StubAdapter(), provenance)
    dest = tmp_path / model["name"] / TASK
    (dest / "verified.json").write_text(
        json.dumps({f.name: file_hash(f) for f in dest.glob("*.parquet")})
    )
    return rows, dest, model, digest, guard


def test_real_runner_manifest_and_complete_shards(tmp_path):
    rows, dest, cfg, digest, guard = frozen_run(tmp_path)
    assert len(load_scored(rows, dest, cfg, digest, guard)) == 19
    with pytest.raises(ValueError, match="incompatible run"):
        load_scored(rows, dest, cfg, "new", guard)
    with pytest.raises(ValueError, match="incompatible run"):
        load_scored(rows, dest, dict(cfg, revision="new"), digest, guard)
    path = next(dest.glob("shard_*.parquet"))
    path.unlink()
    with pytest.raises(ValueError, match="incomplete run"):
        load_scored(rows, dest, cfg, digest, guard)


def test_modified_logits_and_synthetic_runs_are_rejected(tmp_path):
    rows, dest, cfg, digest, guard = frozen_run(tmp_path)
    path = next(dest.glob("shard_*.parquet"))
    table = pq.read_table(path)
    pq.write_table(table.slice(1), path)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_scored(rows, dest, cfg, digest, guard)
    run = json.loads((dest / "run.json").read_text())
    (dest / "run.json").write_text(json.dumps(dict(run, synthetic=True)))
    with pytest.raises(ValueError, match="incompatible"):
        load_scored(rows, dest, cfg, digest, guard)
