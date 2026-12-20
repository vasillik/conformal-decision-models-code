"""Coverage of text-only ranking, nullable targets, immutable query and input panels."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from cdm.data.retrieval import RetrievalIndex, build_rows, disjoint_train
from cdm.models.request import read_rows

LABELS = ("toy:a", "toy:b", "toy:c")
TRAIN = [("card arrival", LABELS[0]), ("online account", LABELS[1]), ("bill payment", LABELS[2])]
LISTS = Path(__file__).resolve().parents[1] / "artifacts/lists"


def test_exclude_case_and_whitespace_overlap():
    assert disjoint_train(TRAIN, ["\n  Card     arrival  "]) == TRAIN[1:]


def test_character_index_is_immutable_and_returns_stable_ties():
    index = RetrievalIndex.tfidf(LABELS, TRAIN)
    before = index.retrieve("CARD   arrival", 3)
    assert before.options[0] == LABELS[0]
    assert before.scores[0] == pytest.approx(1.0)
    assert index.retrieve("??", 3).options == list(LABELS)
    assert index.retrieve("card arrival", 3) == before
    with pytest.raises(ValueError, match="training set"):
        RetrievalIndex.tfidf(LABELS, TRAIN[:2])


def test_cosine_uses_normalized_queries_and_labels():
    index = RetrievalIndex.dense(
        LABELS, np.array([[0, 100], [3, 0], [1, 1]]), lambda xs: [[3, 4]] * len(xs)
    )
    top = index.retrieve("example", 2)
    assert top.options == ["toy:c", "toy:a"]
    np.testing.assert_allclose(top.scores, [7 / 5 / np.sqrt(2), 0.8])
    with pytest.raises(ValueError):
        index.retrieve("example", 4)
    with pytest.raises(ValueError, match="score matrix"):
        RetrievalIndex(LABELS, lambda xs: np.array([[np.nan, 0, 1]])).retrieve("example", 2)


def test_build_preserves_misses_and_never_uses_evaluation_gold_to_select_or_sort():
    base = [
        {"text": x, "base_id": f"toy:{i}", "split": "test", "gold": label[4:]}
        for i, (x, label) in enumerate(TRAIN)
    ]
    permuted = [dict(r, gold=base[i - 1]["gold"]) for i, r in enumerate(base)]
    indices = {
        "tfidf": RetrievalIndex.tfidf(LABELS, TRAIN),
        "bge": RetrievalIndex.dense(LABELS, np.eye(3), lambda xs: [[1, 2, 3]] * len(xs)),
    }
    rows = list(build_rows("toy", base, indices, [1, 2, 3], 7))
    alternate = list(build_rows("toy", permuted, indices, [1, 2, 3], 7))
    assert len({r["item_id"] for r in rows}) == 18
    assert sum(r["gold_idx"] is None for r in rows) > 0
    for a, b in zip(rows, alternate, strict=True):
        assert a["gold"] != b["gold"]
        for key in ["item_id", "ranked_options", "options", "retrieval_scores"]:
            assert a[key] == b[key]
        for r in [a, b]:
            if r["gold"] in r["options"]:
                assert r["gold_in_list"] and r["options"][r["gold_idx"]] == r["gold"]
                assert r["miss_reason"] is None
            else:
                assert not r["gold_in_list"] and r["gold_idx"] is None
                assert r["miss_reason"] == "retrieval_miss"


@pytest.mark.data
def test_retrieval_v1_archived_panel_and_control_hits():
    path = LISTS / "retrieval_v1.jsonl.gz"
    if not path.exists():
        pytest.skip("run experiments/build_retrieval.py first")
    report = json.loads((LISTS / "retrieval_v1_report.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["sha256"]
    assert (
        hashlib.sha256((LISTS / "retrieval_v1_labels.json").read_bytes()).hexdigest()
        == report["labels_sha256"]
    )
    hits = Counter()
    seen = set()
    permutations = {}
    excluded = set()
    for r in read_rows(path):
        assert r["item_id"] not in seen
        seen.add(r["item_id"])
        if r["split"] == "excluded":
            excluded.add(r["base_id"])
        if r["split"] == "test" and r["composition"] == "tfidf":
            hits[r["dataset"], r["K"]] += int(r["gold"] in r["options"])
        key = (r["base_id"], r["K"])
        rank = [r["ranked_options"].index(o) for o in r["options"]]
        assert permutations.setdefault(key, rank) == rank
    assert len(seen) == 45480 and len(permutations) == 22740
    assert excluded == {"banking77:test:1461"}
    assert hits == {
        ("clinc150", 5): 2414,
        ("clinc150", 10): 2449,
        ("clinc150", 20): 2474,
        ("banking77", 5): 1532,
        ("banking77", 10): 1561,
        ("banking77", 20): 1574,
    }
