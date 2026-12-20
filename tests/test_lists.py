import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from cdm.data.lists import (
    LabelSpace,
    balanced_positions,
    build_variants,
    cosine_similarity,
    neighbour_order,
    render_label,
    validate_lists,
)

ROOT = Path(__file__).resolve().parents[1]


def toy_space(n_labels=30, n_domains=3, seed=0):
    rng = np.random.default_rng(seed)
    ids = tuple(f"intent_{i}" for i in range(n_labels))
    domains = tuple(f"d{i % n_domains}" for i in range(n_labels))
    # embeddings clustered by domain, so same-domain labels are similar
    centers = rng.normal(size=(n_domains, 16))
    emb = np.stack([centers[i % n_domains] + 0.3 * rng.normal(size=16) for i in range(n_labels)])
    space = LabelSpace(ids, tuple(render_label(i) for i in ids), domains)
    return space, cosine_similarity(emb)


def toy_rows(n_base=600, ks=(5, 10, 20), seed=1):
    space, sim = toy_space()
    rng = np.random.default_rng(seed)
    base = [f"b{i}" for i in range(n_base)]
    gold = rng.integers(len(space), size=n_base).tolist()
    rows = build_variants(base, [f"text {i}" for i in range(n_base)], gold, space, sim, ks, seed)
    return rows, space, sim


def test_render_label():
    assert render_label("oil_change_how") == "oil change how"
    assert render_label("w2", {"w2": "W-2 form"}) == "W-2 form"


def test_neighbour_order_excludes_self_and_sorts():
    sim = np.array([[1.0, 0.2, 0.9], [0.2, 1.0, 0.5], [0.9, 0.5, 1.0]])
    assert neighbour_order(sim).tolist() == [[2, 1], [2, 0], [0, 1]]


def test_balanced_positions_are_balanced():
    pos = balanced_positions(103, 5, np.random.default_rng(0))
    counts = np.bincount(pos, minlength=5)
    assert counts.max() - counts.min() <= 1


def test_variants_pass_validation():
    rows, space, sim = toy_rows()
    assert len(rows) == 600 * 3 * 2
    report = validate_lists(rows, space, sim)
    assert min(report["chi2_p"].values()) > 0.01
    for k in (5, 10, 20):
        assert report["mean_gold_sim"][f"K{k}/confusable"] > report["mean_gold_sim"][f"K{k}/random"]
    # with 10 labels per domain, K = 5 confusable distractors are all same-domain
    assert report["same_domain_rate"]["K5/confusable"] == 1.0
    assert report["same_domain_rate"]["K5/random"] < 0.5


def test_gold_position_shared_across_compositions():
    rows, _, _ = toy_rows(n_base=50)
    pos = {}
    for r in rows:
        pos.setdefault((r["base_id"], r["K"]), set()).add(r["gold_idx"])
    assert all(len(v) == 1 for v in pos.values())


def test_confusable_distractors_are_nearest_neighbours():
    rows, space, sim = toy_rows(n_base=20)
    idx = space.position()
    nn = neighbour_order(sim)
    for r in rows:
        if r["composition"] == "confusable":
            g = idx[r["gold"]]
            distractors = {idx[o] for o in r["options"] if o != r["gold"]}
            assert distractors == set(nn[g, : r["K"] - 1].tolist())


def test_build_is_deterministic():
    a, _, _ = toy_rows(n_base=40, seed=5)
    b, _, _ = toy_rows(n_base=40, seed=5)
    assert a == b


def test_validation_catches_broken_nesting():
    rows, space, sim = toy_rows(n_base=10)
    bad = [dict(r) for r in rows]
    r20 = next(r for r in bad if r["K"] == 20 and r["composition"] == "random")
    r5 = next(
        r
        for r in bad
        if r["base_id"] == r20["base_id"] and r["K"] == 5 and r["composition"] == "random"
    )
    missing = next(o for o in r5["options"] if o != r5["gold"])
    replacement = next(i for i in space.ids if i not in r20["options"])
    r20["options"] = [replacement if o == missing else o for o in r20["options"]]
    with pytest.raises(AssertionError, match="nested"):
        validate_lists(bad, space, sim)


def test_validation_catches_split_leak():
    rows, space, sim = toy_rows(n_base=10)
    for r in rows:
        r["split"] = "cal"
    rows[0]["split"] = "test"
    with pytest.raises(AssertionError, match="splits"):
        validate_lists(rows, space, sim)


def test_rejects_k_larger_than_label_space():
    space, sim = toy_space(n_labels=10)
    with pytest.raises(ValueError, match="exceeds"):
        build_variants(["b"], ["t"], [0], space, sim, ks=(20,), seed=0)


@pytest.mark.data
def test_built_clinc150_lists():
    """Checks a locally built CLINC150 artifact (run experiments/build_lists.py first)."""
    path = ROOT / "artifacts" / "lists" / "clinc150.jsonl.gz"
    if not path.exists():
        pytest.skip("CLINC150 lists not built")
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    labels = json.loads((ROOT / "artifacts" / "lists" / "clinc150_labels.json").read_text())
    space = LabelSpace(tuple(labels["ids"]), tuple(labels["labels"]), tuple(labels["domains"]))
    emb = np.load(ROOT / "artifacts" / "embeddings" / "clinc150_labels.npy")
    report = validate_lists(rows, space, cosine_similarity(emb.astype(np.float64)))
    assert len(rows) == 4500 * 6
    assert min(report["chi2_p"].values()) > 0.01
    n_base = {
        s: len({r["base_id"] for r in rows if r["split"] == s}) for s in ("fit", "cal", "test")
    }
    assert n_base == {"fit": 500, "cal": 1500, "test": 2500}
