"""The PyTorch runner: fixed chunks, resume after a crash, skipped lists."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cdm.infer.torch_runner import (
    RunConfig,
    chunks_of,
    done_chunks,
    load_logits,
    score_chunks_torch,
)
from cdm.models.kev import EncodedRow
from cdm.models.request import DecisionRequest

ROOT = Path(__file__).resolve().parents[1]


class FakeAdapter:
    temperature = 1.0

    def __init__(self, fail_at_call=None, refuse=()):
        self.calls, self.fail_at_call, self.refuse = 0, fail_at_call, set(refuse)

    def encode(self, req):
        if req.item_id in self.refuse:
            raise ValueError("this model cannot take the list")
        n = 5 + len(req.options)
        return EncodedRow(ids=list(range(n)), decide=n - 1, opts=[])

    def score(self, encs, reqs, token_budget):
        self.calls += 1
        if self.calls == self.fail_at_call:
            raise RuntimeError("simulated crash")
        return [
            np.arange(len(q.options), dtype=np.float32) + e.ids[0]
            for e, q in zip(encs, reqs, strict=True)
        ]


def rows_and_requests(n=23):
    rows, reqs = [], {}
    for i in range(n):
        k = 5 if i % 2 else 10
        r = {
            "item_id": f"it{i:03d}",
            "base_id": f"b{i // 2}",
            "split": "test",
            "K": k,
            "composition": "random",
            "options": [f"o{j}" for j in range(k)],
            "gold_idx": i % k,
        }
        rows.append(r)
        reqs[r["item_id"]] = DecisionRequest(
            r["item_id"], "s", "q", tuple(r["options"]), r["gold_idx"]
        )
    return rows, reqs


PROV = {
    "model": "fake",
    "family": "kev",
    "hf_id": "x",
    "hf_revision": "r",
    "temperature_shipped": 1.0,
    "precision": "bf16",
    "backend": "test",
    "backend_version": "0",
    "code_commit": "c",
    "prompt": "p",
}


def test_chunks_are_fixed_by_item_id():
    rows, _ = rows_and_requests()
    a = chunks_of(rows, 5)
    b = chunks_of(list(reversed(rows)), 5)
    assert [[r["item_id"] for r in c] for c in a] == [[r["item_id"] for r in c] for c in b]
    assert [len(c) for c in a] == [5, 5, 5, 5, 3]


def test_resume_after_crash_gives_identical_output(tmp_path):
    rows, reqs = rows_and_requests()
    cfg = RunConfig(model={"name": "fake"}, dataset="d", chunk_size=5, out_dir=tmp_path)
    try:
        score_chunks_torch(cfg, rows, reqs, FakeAdapter(fail_at_call=3), PROV)
    except RuntimeError:
        pass
    out = tmp_path / "fake" / "d"
    assert done_chunks(out) == {0, 1}
    assert not list(out.glob("*.partial"))
    summary = score_chunks_torch(cfg, rows, reqs, FakeAdapter(), PROV)
    assert summary["scored_now"] == 3 and done_chunks(out) == {0, 1, 2, 3, 4}
    resumed = load_logits(out)
    clean_dir = tmp_path / "clean"
    cfg2 = RunConfig(model={"name": "fake"}, dataset="d", chunk_size=5, out_dir=clean_dir)
    score_chunks_torch(cfg2, rows, reqs, FakeAdapter(), PROV)
    clean = load_logits(clean_dir / "fake" / "d")
    assert resumed.column("logits").to_pylist() == clean.column("logits").to_pylist()
    assert resumed.num_rows == 23 and len(set(resumed.column("item_id").to_pylist())) == 23
    run = json.loads((out / "run.json").read_text())
    assert run["n_chunks"] == 5 and run["n_rows"] == 23


def test_lists_the_run_cannot_take_are_skipped(tmp_path):
    rows, reqs = rows_and_requests()
    cfg = RunConfig(model={"name": "fake"}, dataset="d", chunk_size=5, out_dir=tmp_path, max_k=5)
    summary = score_chunks_torch(cfg, rows, reqs, FakeAdapter(refuse=["it001"]), PROV)
    out = tmp_path / "fake" / "d"
    n_above_k = sum(1 for r in rows if r["K"] > 5)
    assert summary["skipped"] == n_above_k + 1
    skipped = [json.loads(line) for line in (out / "skipped.jsonl").read_text().splitlines()]
    assert {s["item_id"] for s in skipped} == {r["item_id"] for r in rows if r["K"] > 5} | {"it001"}
    assert any("cannot take the list" in s["reason"] for s in skipped)
    kept = load_logits(out)
    assert kept.num_rows == 23 - summary["skipped"]
    assert kept.column("K").to_pylist() == [5] * (23 - n_above_k - 1)


def test_resume_requires_same_model_inputs_and_batching(tmp_path):
    rows, reqs = rows_and_requests()
    cfg = RunConfig({"name": "fake"}, "d", chunk_size=5, out_dir=tmp_path)
    score_chunks_torch(cfg, rows, reqs, FakeAdapter(), PROV)
    out = tmp_path / "fake/d"
    original = (out / "run.json").read_bytes()
    for changed in (
        replace(cfg, chunk_size=6),
        replace(cfg, token_budget=10),
        replace(cfg, model={**cfg.model, "max_score_tokens": 10}),
        replace(cfg, max_k=5),
    ):
        with pytest.raises(ValueError, match="incompatible run"):
            score_chunks_torch(changed, rows, reqs, FakeAdapter(), PROV)
    reqs["it000"] = replace(reqs["it000"], instruction="new prompt")
    with pytest.raises(ValueError, match="incompatible run"):
        score_chunks_torch(cfg, rows, reqs, FakeAdapter(), PROV)
    assert (out / "run.json").read_bytes() == original
    shutil.copyfile(out / "shard_00000.parquet", out / "shard_00001.parquet")
    with pytest.raises(ValueError, match="incompatible shard"):
        load_logits(out)


def test_study_checks_checkpoint_panel_and_shards(tmp_path, monkeypatch):
    from experiments import study

    from cdm.infer.torch_runner import input_digest

    monkeypatch.setattr(study, "MODELS", tmp_path)
    (tmp_path / "fake.yaml").write_text("family: kev\nrevision: r\nhub_id: x\n")
    rows, requests = rows_and_requests()
    cfg = RunConfig(model={"name": "fake"}, dataset="d", chunk_size=5, out_dir=tmp_path)
    score_chunks_torch(cfg, rows, requests, FakeAdapter(), dict(PROV, prompt="kev-encode-v1"))
    folder = tmp_path / "fake/d"
    checks = {p.name: study.sha256(p) for p in folder.glob("shard_*.parquet")}
    (folder / "verified.json").write_text(json.dumps(checks))
    digest = input_digest([rows], requests)
    study.verify_scores(folder, "fake", "d", rows, digest)
    with pytest.raises(ValueError, match="inputs differ"):
        study.verify_scores(folder, "fake", "d", rows, "other")
    with pytest.raises(ValueError, match="options differ"):
        study.verify_scores(folder, "fake", "d", [dict(rows[0], options=[]), *rows[1:]], digest)
    next(folder.glob("shard_*.parquet")).unlink()
    with pytest.raises(ValueError, match="modified shards"):
        study.verify_scores(folder, "fake", "d", rows, digest)
