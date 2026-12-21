"""FewRel source validation, strict duplicate exclusion and deterministic assignment."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from experiments import fewrel_source

    return fewrel_source


@pytest.fixture
def row():
    return {
        "tokens": ["Rome", "is", "where", "A", "B", "lives", "."],
        "h": ["A B", "Q123", [[3, 4]]],
        "t": ["Rome", "Q999", [[0]]],
    }


def test_direction_surface_and_no_relation_in_request(source, row):
    forward = source.Example.parse(row, "P1")
    other = source.Example.parse(row, "P2")
    reverse = source.Example.parse(dict(row, h=row["t"], t=row["h"]), "P2")
    assert forward.text == "[T] Rome [/T] is where [H] A B [/H] lives ."
    assert reverse.text == "[H] Rome [/H] is where [T] A B [/T] lives ."
    assert forward.fingerprints == reverse.fingerprints
    assert forward.as_row()["base_id"] == other.as_row()["base_id"]
    assert forward.as_row()["base_id"] != reverse.as_row()["base_id"]
    assert row["tokens"] == ["Rome", "is", "where", "A", "B", "lives", "."]


@pytest.mark.parametrize(
    "change",
    [
        {"h": ["A B", "Q1", [[3, 5]]]},
        {"h": ["A B", "Q1", [[3, 3]]]},
        {"h": ["A B", "Q1", [[3, -1]]]},
        {"h": ["Rome", "Q1", [[0]]]},
        {"h": ["X", "Q1", [[3, 4]]]},
        {"h": ["A B", "Q1", []]},
        {"h": ["A B", "P1", [[3, 4]]]},
        {"h": ["A B", "Q1", [[True]]]},
        {"t": ["Rome", "Q2", [[100]]]},
        {"tokens": ["Rome", "[H]", "where", "A", "B", "lives", "."]},
    ],
)
def test_invalid_annotations_fail(source, row, change):
    with pytest.raises(ValueError):
        source.Example.parse(dict(row, **change), "P1")


def test_ambiguous_names_and_mentions_are_excluded(source, row):
    more = [*row["tokens"], "Rome"]
    assert source.Example.parse(dict(row, tokens=more), "P1").exclusions == ("repeated_surface",)
    annotated = dict(row, tokens=more, t=["Rome", "Q999", [[0], [7]]])
    assert source.Example.parse(annotated, "P1").exclusions == ("multiple_mentions",)
    same = dict(row, t=["Rome", "Q123", [[0]]])
    assert source.Example.parse(same, "P1").exclusions == ("self_link",)
    empty = dict(row, tokens=row["tokens"] + ["\u00a0"])
    assert source.Example.parse(empty, "P1").exclusions == ("blank_token",)


def test_discard_whole_duplicate_components_before_sampling(source, row):
    # The first and second rows share an unordered QID pair. The second and
    # third share a sentence template. The third and fourth share only names.
    other = {
        "tokens": ["Lima", "was", "built", "by", "C", "in", "2006"],
        "h": ["Lima", "Q999", [[0]]],
        "t": ["C", "Q123", [[4]]],
    }
    third = {
        "tokens": ["Berlin", "was", "built", "by", "D", "in", "1932"],
        "h": ["Berlin", "Q10", [[0]]],
        "t": ["D", "Q11", [[4]]],
    }
    fourth = {
        "tokens": ["D", "visited", "BERLIN", "several", "times"],
        "h": ["D", "Q12", [[0]]],
        "t": ["Berlin", "Q13", [[2]]],
    }
    retained = {
        "tokens": ["E", "was", "born", "in", "F"],
        "h": ["E", "Q14", [[0]]],
        "t": ["F", "Q15", [[4]]],
    }
    groups, stats = source.isolate({"P1": [row, retained], "P2": [third, other, fourth]})
    assert groups == {"fewrel:P1": [source.Example.parse(retained, "P1").as_row()]}
    assert stats["excluded_count"] == 4
    assert stats["exclusion_counts_overlapping"] == {
        "qid_pair": 2,
        "masked_template": 2,
        "name_pair": 2,
    }


def test_sentence_identity_and_catalog_validation(source, row):
    duplicate = dict(row, tokens=["ＲＯＭＥ", "is", "where", "A", "B", "lives", "!"])
    groups, stats = source.isolate({"P1": [row], "P2": [duplicate]})
    assert not groups
    assert stats["exclusion_counts_overlapping"]["sentence"] == 2
    raw = {"P2": [], "P1": []}
    names = {"P1": ["place of birth"], "P2": ["Place-of-birth"]}
    with pytest.raises(ValueError, match="colliding"):
        source.catalog(raw, names)
    with pytest.raises(ValueError, match="Unknown"):
        source.catalog(raw, {"P1": ["missing"]})
    labels = source.catalog(raw, dict(names, P2=["occupation"]))
    assert labels == {"ids": ["fewrel:P1", "fewrel:P2"], "labels": ["place of birth", "occupation"]}


def test_quota_assignment_order_invariance_and_single_variant(source):
    ids = ["fewrel:P1", "fewrel:P2"]
    quotas = dict(index=2, fit=3, cal=12, risk=10, test=5)
    groups = {
        key: [
            dict(base_id=f"fewrel:{i}", text=f"row {i}", cluster=i, gold=key)
            for i in range(50 * j, 50 * (j + 1))
        ]
        for j, key in enumerate(ids)
    }
    rows = source.assign(groups, ids, quotas)
    assert rows == source.assign({k: v[::-1] for k, v in groups.items()}, ids[::-1], quotas)
    assert Counter((r["gold"], r["split"]) for r in rows) == {
        (k, split): count for k in ids for split, count in quotas.items()
    }
    for r in rows:
        if r["split"] in ("cal", "risk"):
            digest = hashlib.sha256(("20261231/cell/" + r["base_id"]).encode()).digest()
            k, g = divmod(int.from_bytes(digest, "big") % 6, 2)
            assert r["cell"] == f"{[5, 10, 20][k]}/{['tfidf', 'bge'][g]}"
        else:
            assert "cell" not in r
    with pytest.raises(ValueError, match="Insufficient"):
        source.assign(groups, ids)
    with pytest.raises(ValueError, match="Duplicate"):
        source.assign(dict.fromkeys(ids, groups[ids[0]]), ids, quotas)


def test_no_overwrites_or_implicit_downloads(source, tmp_path, monkeypatch):
    monkeypatch.setattr(source, "OUT", tmp_path)
    with pytest.raises(FileNotFoundError):
        source.source_bytes("LICENSE", False)
    f = tmp_path / "LICENSE"
    source.write_once(f, b"tampered")
    source.write_once(f, b"tampered")
    with pytest.raises(ValueError, match="does not match"):
        source.source_bytes("LICENSE", True)
    with pytest.raises(ValueError, match="changed"):
        source.write_once(f, b"new")
    assert f.read_bytes() == b"tampered"
    assert f.stat().st_mode & 0o077 == 0


@pytest.mark.data
def test_actual_fewrel_freeze_offline(source):
    if not (source.OUT / "manifest.json").is_file():
        pytest.skip("Prepare the local FewRel panel first")
    manifest = source.prepare(False)
    assert manifest["sha256"] == source.FROZEN
    assert manifest["counts"] == {
        "index": 6400,
        "fit": 512,
        "cal": 1920,
        "risk": 1024,
        "test": 2944,
    }
    rows = [json.loads(s) for s in (source.OUT / "roles.jsonl").read_text().splitlines()]
    assert len({tuple(sorted([r["h_id"], r["t_id"]])) for r in rows}) == len(rows) == 12_800
    assert min(manifest["eligible_by_relation"].values()) >= 200
    assert manifest["excluded_count"] + manifest["eligible_count"] == 44_800
    assert all(0 < manifest["cells"][split][k] for split in ("cal", "risk") for k in source.CELLS)
