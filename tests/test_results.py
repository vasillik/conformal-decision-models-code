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


def test_fewrel_transfer_and_workload():
    from make_tables import transfer

    summary = list(transfer(TABLES))
    assert len(summary) == 6
    for (_, gap, lo, hi, level, n, wrong, ranked), expected in zip(
        summary[:2],
        [(3.82, 1.57, 5.87, 2806, 545, 424), (2.41, 0.35, 4.70, 1322, 211, 165)],
        strict=True,
    ):
        assert level == 97.5 and 0 < lo < 3 < hi
        assert (gap, lo, hi, n, wrong, ranked) == pytest.approx(expected, abs=0.005)
    for row in read(TABLES / "fewrel_quota.csv"):
        n = int(row["n"])
        diff = int(row["signed_errors"]) - int(row["reference_errors"])
        assert n == 5888 and int(row["draws"]) == 2000
        assert float(row["delta_per_1000"]) == pytest.approx(1000 * diff / n)
        if row["quota"] == "per_retriever" and row["reference"] == "grouped_lac":
            assert diff < 0 and float(row["ci95_hi"]) < 0


def test_fewrel_group_totals_by_retriever():
    counts = read(TABLES / "fewrel_retrieval.csv")
    assert len(counts) == 324
    for row in read(TABLES / "fewrel.csv"):
        parts = [
            r
            for r in counts
            if r["k"] == "20" and all(r[k] == row[k] for k in ("model", "rule", "method"))
        ]
        assert {p["retriever"]: int(p["retrieved"]) for p in parts} == {"tfidf": 2839, "bge": 2401}
        for key, source in (
            ("n", "n"),
            ("hits", "retrieved"),
            ("covered", "covered"),
            ("accepted", "accepted"),
            ("wrong_automatic", "wrong_singleton"),
        ):
            assert sum(int(r[source]) for r in parts) == int(row[key])
        assert int(row["high_hits"]) + int(row["low_hits"]) == int(row["hits"]) == 5240
        assert int(row["high_covered"]) + int(row["low_covered"]) == int(row["covered"])
        gap = int(row["high_covered"]) / int(row["high_hits"]) - int(row["low_covered"]) / int(
            row["low_hits"]
        )
        assert float(row["gap_pp"]) == pytest.approx(100 * gap)
