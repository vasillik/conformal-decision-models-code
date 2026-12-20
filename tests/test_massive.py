"""Structural checks for the fixed MASSIVE protocol, without scoring any model."""

import hashlib
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from cdm.data.retrieval import RetrievalIndex
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    return runpy.run_path(str(ROOT / "experiments/build_massive.py"))


def test_single_assignment_survives_retrieval_miss(builder):
    base = [
        dict(base_id=f"massive:en-US:{i}", text=str(i), split=s, gold="21", cell=c)
        for i, (s, c) in enumerate(
            [("cal", "5/tfidf"), ("risk", "20/bge"), ("fit", None), ("test", None)]
        )
    ]
    labels = tuple(f"massive:{i}" for i in range(22))
    index = RetrievalIndex(labels, lambda x: np.ones((len(x), len(labels))))
    indices = {"tfidf": index, "bge": index}
    rows = list(builder["panel"](base, indices))
    assert len(rows) == 14
    assert (rows[0]["K"], rows[0]["composition"]) == (5, "tfidf")
    assert (rows[1]["K"], rows[1]["composition"]) == (20, "bge")
    assert all(r["gold_idx"] is None and not r["gold_in_list"] for r in rows)
    valid = list(builder["panel"]([dict(r, gold="0") for r in base], indices))
    for a, b in zip(rows, valid, strict=True):
        assert a["item_id"] == b["item_id"] and a["options"] == b["options"]
        assert b["options"][b["gold_idx"]] == b["gold"]
    with pytest.raises(ValueError, match="duplicate base IDs"):
        list(builder["panel"](base + base, indices))
    with pytest.raises(ValueError, match="assigned cells"):
        list(builder["panel"]([dict(base[0], cell="10/unknown")], indices))


def test_changed_roles_fail_before_encoding(builder, monkeypatch, tmp_path):
    monkeypatch.setattr(builder["frozen"], "OUT", tmp_path)
    (tmp_path / "roles.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="changed role assignment"):
        builder["load_inputs"](tmp_path)


@pytest.mark.data
def test_massive_frozen_panel(builder):
    folder = ROOT / "artifacts/lists"
    path = folder / "massive_v1.jsonl.gz"
    if not path.exists():
        pytest.skip("Run experiments/prepare_data.py first")
    report = json.loads((folder / "massive_v1_report.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["sha256"]
    labels = json.loads((folder / "massive_v1_labels.json").read_text())
    assert len(set(labels["ids"])) == len(set(labels["labels"])) == 60
    prep = ROOT / "results/logits/_prep"
    worker_bytes = (prep / "massive_workers.json").read_bytes()
    assert hashlib.sha256(worker_bytes).hexdigest() == report["worker_mapping_sha256"]
    workers = json.loads(worker_bytes)
    assert all(isinstance(w, str) and w for w in workers.values())
    frozen = (prep / "holdout-v1/roles.jsonl").read_bytes()
    assert hashlib.sha256(frozen).hexdigest() == builder["frozen"].ROLES_SHA256
    roles = {
        r["base_id"]: r
        for r in map(json.loads, frozen.splitlines())
        if r["role"] in builder["COUNTS"]
    }
    assert len(roles) == 6430 and roles.keys() == workers.keys()
    cells = defaultdict(list)
    for r in read_rows(path):
        b = r["base_id"]
        role = roles[b]
        assert "worker" not in r and "worker_id" not in r
        assert r["split"] == role["role"]
        assert hashlib.sha256(r["text"].encode()).hexdigest() == role["text_sha256"]
        assert r["item_id"] == f"{b}|K{r['K']}|{r['composition']}"
        assert set(r["options"]) <= set(labels["ids"]) and r["gold"] in labels["ids"]
        assert len(set(r["options"])) == r["K"]
        assert sorted(r["options"]) == sorted(r["ranked_options"])
        assert len(r["retrieval_scores"]) == r["K"] and np.all(np.diff(r["retrieval_scores"]) <= 0)
        if r["gold_idx"] is None:
            assert r["gold"] not in r["options"] and r["miss_reason"] == "retrieval_miss"
            assert not r["gold_in_list"]
        else:
            assert r["gold_in_list"] and r["miss_reason"] is None
            assert r["options"][r["gold_idx"]] == r["gold"]
        cells[b].append(f"{r['K']}/{r['composition']}")
    assert cells.keys() == roles.keys()
    assert Counter(map(len, cells.values())) == {1: 3001, 6: 3429}
    for b, v in cells.items():
        assert v == ([roles[b]["cell"]] if "cell" in roles[b] else builder["CELLS"])
