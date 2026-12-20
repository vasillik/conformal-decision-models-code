"""Numerical checks that require only the published tables and class index."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml
from make_tables import MODELS, read, summarize

from cdm.data.embed import reference_embeddings

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"


def test_primary_contrasts_and_decisions():
    results = list(summarize(TABLES))
    assert len(results) == 6
    assert results[0][1:] == pytest.approx((13.90, 2.62, 201, 178), abs=0.005)
    assert results[1][1:] == pytest.approx((10.61, -0.04, -873, -474), abs=0.005)
    for model in MODELS:
        for rule in ("pool", "K_gap"):
            detail = [
                r for r in read(TABLES / "massive.csv") if r["model"] == model and r["rule"] == rule
            ]
            (total,) = [
                r
                for r in read(TABLES / "retrieval.csv")
                if r["model"] == model
                and r["rule"] == rule
                and r["dataset"] == "massive"
                and r["slice"] == "K20"
                and r["method"] == "lac"
            ]
            for key, source in (
                ("lists", "n"),
                ("hits", "retrieved"),
                ("covered", "covered"),
                ("accepted", "accepted"),
                ("wrong", "wrong_singleton"),
            ):
                assert sum(int(r[key]) for r in detail) == int(total[source])


def test_common_quota_and_full_inventory():
    ranking = read(TABLES / "ranking.csv")
    assert len(ranking) == 72 and all(r["accepted"] == r["cp_accepted"] for r in ranking)
    full = [r for r in read(TABLES / "full_catalog.csv") if r["arm"] == "full"]
    assert {r["model"] for r in full} == {"laya-421m"}
    assert {int(r["K"]) for r in full} == {60, 77, 150}
    assert all(r["retrieved"] == r["n"] for r in full)


def test_cost_audit():
    rows = read(TABLES / "cost.csv")
    assert len(rows) == 108
    assert not any(max(float(r["upper_left"]), float(r["upper_right"])) <= 0 for r in rows)
    favorable = []
    for r in rows:
        errors = int(r["added_errors"]) - int(r["removed_errors"])
        referrals = int(r["removed"]) - int(r["added"])
        if all(10 * errors + fee * referrals <= 0 for fee in (1, 5)):
            favorable.append((r["model"], r["dataset"], r["rule"]))
    assert len(set(favorable)) == len(favorable) == 10


def test_label_index(tmp_path):
    folder = ROOT / "configs/data"
    spec = yaml.safe_load((folder / "banking77.yaml").read_text())["embedding"]
    path = folder / spec["reference"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
    vectors = np.load(path, allow_pickle=False)
    assert vectors.shape == (77, 1024)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="Class order"):
        reference_embeddings(["wrong"], spec, tmp_path / "labels.npy", path)
