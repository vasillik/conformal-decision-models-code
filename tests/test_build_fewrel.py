"""Small offline fixtures for the index, retrieval misses and candidate presentation."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def build(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import build_fewrel

    return build_fewrel


def example(build):
    ids = [f"fewrel:P{j}" for j in range(25)]
    labels = {"ids": ids, "labels": [f"label-{j}" for j in range(25)]}
    train = [(f"sample {j}", y) for j, y in enumerate(ids)]
    base = [
        dict(text=f"test {i}", split=role, base_id=f"fewrel:fixture{i}", gold="P24", cell=cell)
        for i, (role, cell) in enumerate([("test", None), ("cal", "5/bge"), ("risk", "20/tfidf")])
    ]
    emb = np.zeros((28, 1024), np.float32)
    emb[:, 0] = 1
    return base, build.matrices(labels, train, base, emb)


def test_target_hidden_on_calibration_miss(build):
    base, indices = example(build)
    rows = list(build.panel(base, indices))
    assert len(rows) == 8
    cal = rows[6]
    assert cal["split"] == "cal" and cal["K"] == 5 and cal["composition"] == "bge"
    assert cal["gold_idx"] is None and not cal["gold_in_list"]
    assert rows[-1]["split"] == "risk"
    assert cal["ranked_options"] == [f"fewrel:P{j}" for j in range(5)]
    for left, right in zip(rows[:6:2], rows[1:6:2], strict=True):
        assert [left["ranked_options"].index(x) for x in left["options"]] == [
            right["ranked_options"].index(x) for x in right["options"]
        ]
    build.verify_gold_blind(base, indices, rows)
    rows[0]["text"] = "wrong"
    with pytest.raises(ValueError, match="target"):
        build.verify_gold_blind(base, indices, rows)


def test_duplicate_is_rejected(build):
    base, indices = example(build)
    with pytest.raises(ValueError, match="duplicate"):
        list(build.panel([base[0], base[0]], indices))


def test_freeze_is_immutable(build, tmp_path):
    p = tmp_path / "freeze.bin"
    build.freeze(p, b"sample", False)
    build.freeze(p, b"sample", True)
    with pytest.raises(ValueError, match="changed"):
        build.freeze(p, b"another", False)
    assert p.read_bytes() == b"sample"


def test_invalid_vectors_rejected(build):
    with pytest.raises(ValueError, match="shape"):
        build.matrices({"ids": ["a"]}, [], [], np.empty((1, 10), dtype=np.float32))
    with pytest.raises(ValueError, match="Unnormalized"):
        build.matrices({"ids": ["a"]}, [], [], np.zeros((1, 1024), dtype=np.float32))
