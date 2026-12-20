"""Freeze MASSIVE en-US request roles and calibration assignments before scoring.

Only three pinned English parquet files can be downloaded (--download-en).
Other corpora and tokenizer files must be present in the local Hub cache.
Never read inference results or model weights. Existing snapshots are verified,
never updated in place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/logits/_prep/holdout-v1"
SOURCE = "AmazonScience/massive"
REV = "ed58ac423a2f4121720918bf5301577edce4ffd3"
SPLITS = {
    "test": ("test", 2974, "c418da9a5f3a7425b5cf44941bcea032a31040dbda2da85e0dd9323785c7731e"),
    "validation": ("dev", 2033, "cf22bf142963c86ee164c5bb1fe22c67c1261df5c52dfd7217ea87b977c7bb43"),
    "train": ("train", 11514, "9c8b3ce8a96ec3b0d4aee104d8778d9f6bacdbd18f2cea232f6d8333d24401b1"),
}
CELLS = [f"{k}/{g}" for k in (5, 10, 20) for g in ("tfidf", "bge")]
SEED = 20261222
ROLES_SHA256 = "3d2b430b883991837a7471d18d55d7f690837aeeb2c3ec64eb67067d63383fb4"


def digest(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def key(text):
    return digest(" ".join(unicodedata.normalize("NFKC", text).casefold().split()))


def local(cache, name, rev, kind="models"):
    return cache / (kind + "--" + name.replace("/", "--")) / "snapshots" / rev


def read_english(cache, download, hashes):
    records, labels, ids = [], [], set()
    for part, (partition, n, expected) in SPLITS.items():
        name = f"en-US/{part}/0000.parquet"
        path = local(cache, SOURCE, REV, "datasets") / name
        if not path.exists() and download:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    SOURCE,
                    name,
                    revision=REV,
                    repo_type="dataset",
                    cache_dir=str(cache),
                    token=False,
                )
            )
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[name] != expected:
            raise ValueError(f"{name}: wrong MASSIVE bytes")
        t = pq.read_table(path, columns=["id", "locale", "partition", "utt", "intent", "worker_id"])
        names = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
        if len(t) != n or len(set(names)) != 60 or (labels and names != labels):
            raise ValueError(f"{name}: split or label mismatch")
        labels = names
        for r in t.to_pylist():
            if r["locale"] != "en-US" or r["partition"] != partition or r["id"] in ids:
                raise ValueError(f"{name}: inconsistent partition, locale or ID")
            if not r["utt"].strip() or not 0 <= r["intent"] < 60:
                raise ValueError(f"{name}: invalid text or intent")
            ids.add(r["id"])
            records.append(
                dict(
                    base_id="massive:en-US:" + r["id"],
                    source=part,
                    text=r["utt"],
                    intent=r["intent"],
                    worker=r["worker_id"],
                    key=key(r["utt"]),
                )
            )
    return records, labels


def old_texts(cache, hashes):
    pilot = {}
    for ds in ["clinc150", "banking77"]:
        cfg = yaml.safe_load((ROOT / f"configs/data/{ds}.yaml").read_text())
        folder = local(cache, cfg["hf_id"], cfg["hf_revision"], "datasets") / cfg.get(
            "hf_config", "data"
        )
        for part in SPLITS if ds == "clinc150" else ("train", "test"):
            path = folder / f"{part}-00000-of-00001.parquet"
            ref = f"{ds}@{cfg['hf_revision']}/{part}"
            hashes[ref] = hashlib.sha256(path.read_bytes()).hexdigest()
            pilot[ref] = {key(t) for t in pq.read_table(path, columns=["text"])["text"].to_pylist()}
    return pilot


def assign(records, pilot):
    """Fixed precedence test > dev > train. Drop ambiguous duplicates as a group."""
    groups = defaultdict(list)
    for r in records:
        groups[r["key"]].append(r)
    train = []
    for h, rows in groups.items():
        overlaps = sorted(ref for ref in pilot if h in pilot[ref])
        ambiguous = len({r["intent"] for r in rows}) > 1
        ordered = sorted(rows, key=lambda r: (list(SPLITS).index(r["source"]), r["base_id"]))
        for i, r in enumerate(ordered):
            r["overlap"] = overlaps
            if overlaps:
                r["role"] = "excluded_pilot"
            elif ambiguous:
                r["role"] = "excluded_conflict"
            elif i:
                r["role"] = "excluded_duplicate"
            elif r["source"] == "train":
                train.append(r)
            else:
                r["role"] = "test" if r["source"] == "test" else "cal"
    train.sort(key=lambda r: digest(f"{SEED}/role/{r['base_id']}"))
    for i, r in enumerate(train):
        r["role"] = "fit" if i < 500 else "risk" if i < 1500 else "index"
    return groups


def freeze(cache, download):
    hashes = {}
    records, labels = read_english(cache, download, hashes)
    pilot = old_texts(cache, hashes)
    groups = assign(records, pilot)
    active = [r for r in records if not r["role"].startswith("excluded")]
    if len(active) != len({r["key"] for r in active}) or any(r["overlap"] for r in active):
        raise ValueError("non-disjoint request assignments")
    if len({r["intent"] for r in active if r["role"] == "index"}) != 60:
        raise ValueError("missing train intent")
    manifest = []
    for r in sorted(records, key=lambda r: r["base_id"]):
        row = {k: r[k] for k in ("base_id", "role", "source", "overlap")}
        row.update(text_sha256=digest(r["text"]), normalized_sha256=r["key"])
        if r["role"] in ("risk", "cal"):
            h = digest(f"{SEED}/cell/{r['base_id']}")
            row["cell"] = CELLS[int(h, 16) % len(CELLS)]
        manifest.append(row)
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in manifest)
    if digest(body) != ROLES_SHA256:
        raise ValueError("role assignments differ from the frozen MASSIVE v1 split")
    cal_workers = {r["worker"] for r in active if r["role"] == "cal"}
    test_workers = {r["worker"] for r in active if r["role"] == "test"}
    print(
        "SLURP workers cal/test/shared:",
        len(cal_workers),
        len(test_workers),
        len(cal_workers & test_workers),
    )
    meta = {
        "dataset": SOURCE,
        "revision": REV,
        "locale": "en-US",
        "license": "CC-BY-4.0",
        "seed": SEED,
        "input_sha256": hashes,
        "roles_sha256": digest(body),
        "cell_order": CELLS,
        "counts": {
            p: dict(Counter(r["role"] for r in records if r["source"] == p)) for p in SPLITS
        },
        "cells": {
            s: dict(Counter(r["cell"] for r in manifest if r["role"] == s)) for s in ["risk", "cal"]
        },
        "pilot_overlaps": {k: len(v & groups.keys()) for k, v in pilot.items()},
        "duplicate_groups": sum(len(v) > 1 for v in groups.values()),
        "conflict_groups": sum(len({r["intent"] for r in v}) > 1 for v in groups.values()),
    }
    summary = json.dumps(meta, sort_keys=True, indent=2) + "\n"
    outputs = {"roles.jsonl": body, "manifest.json": summary}
    if OUT.exists():
        if any((OUT / name).read_text() != data for name, data in outputs.items()):
            raise ValueError(
                "holdout-v1 drift, leave the original intact and version any new split"
            )
    else:
        OUT.mkdir(mode=0o700, parents=True)
        for name, data in outputs.items():
            (OUT / name).write_text(data)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-en", action="store_true")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub",
    )
    args = parser.parse_args()
    freeze(args.cache, args.download_en)
