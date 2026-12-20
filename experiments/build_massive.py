"""Build the held-out English MASSIVE lists on CPU from the frozen assignment.

Run experiments/freeze_holdout.py first. Only the preassigned variant is stored for
calibration and risk. This script reports structural counts and hashes only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

import freeze_holdout as frozen
from build_retrieval import CFG as PILOT
from build_retrieval import LISTS, ROOT, digest, query_embeddings
from cdm.data.retrieval import RetrievalIndex, build_rows, disjoint_train

CFG = yaml.safe_load((ROOT / "configs/data/massive_v1.yaml").read_text())
PREP = ROOT / "results/logits/_prep"
COUNTS = {"fit": 500, "cal": 2001, "risk": 1000, "test": 2929}
CELLS = [f"{k}/{g}" for k in CFG["ks"] for g in CFG["compositions"]]


def load_inputs(cache):
    if (
        CFG["seed"] != frozen.SEED
        or CFG["roles_sha256"] != frozen.ROLES_SHA256
        or CFG["hf_id"] != frozen.SOURCE
        or CFG["hf_revision"] != frozen.REV
        or CFG["locale"] != "en-US"
        or CELLS != frozen.CELLS
        or any(CFG[k] != PILOT[k] for k in ("instruction", "embedding", "ks", "compositions"))
    ):
        raise ValueError("MASSIVE configuration or retrieval method changed")
    body = (frozen.OUT / "roles.jsonl").read_bytes()
    if digest(body) != frozen.ROLES_SHA256:
        raise ValueError("changed role assignment")
    roles = [json.loads(s) for s in body.splitlines()]
    hashes = {}
    records, names = frozen.read_english(cache, False, hashes)
    source = {r["base_id"]: r for r in records}
    if set(source) != {r["base_id"] for r in roles} or len(source) != len(roles):
        raise ValueError("frozen IDs do not match source records")
    train, base, workers = [], [], {}
    seen = set()
    for assignment in roles:
        b, split = assignment["base_id"], assignment["role"]
        r = source[b]
        if (
            assignment["normalized_sha256"] != r["key"]
            or assignment["text_sha256"] != frozen.digest(r["text"])
            or assignment["source"] != r["source"]
        ):
            raise ValueError(f"{b}: input differs from frozen record")
        if split.startswith("excluded"):
            continue
        if r["key"] in seen or assignment["overlap"]:
            raise ValueError(f"{b}: duplicate or pilot overlap")
        seen.add(r["key"])
        label = names[r["intent"]]
        if split == "index":
            train.append((r["text"], "massive:" + label))
            continue
        cell = assignment.get("cell")
        if split in ("risk", "cal"):
            idx = int(frozen.digest(f"{frozen.SEED}/cell/{b}"), 16) % len(CELLS)
            if cell != CELLS[idx]:
                raise ValueError(f"{b}: assigned variant mismatch")
        elif cell is not None or split not in ("fit", "test"):
            raise ValueError(f"{b}: unexpected role or cell")
        if r["worker"] is None:
            raise ValueError(f"{b}: missing worker")
        workers[b] = str(r["worker"])
        base.append(dict(base_id=b, split=split, text=r["text"], gold=label, cell=cell))
    if (
        Counter(r["split"] for r in base) != COUNTS
        or len(train) != 9792
        or disjoint_train(train, [r["text"] for r in base]) != train
    ):
        raise ValueError("unexpected roles or overlapping index")
    labels = {
        "ids": ["massive:" + x for x in sorted(names)],
        "labels": [x.replace("_", " ") for x in sorted(names)],
    }
    if len(set(labels["labels"])) != 60:
        raise ValueError("ambiguous displayed label names")
    return train, base, workers, labels, hashes


def panel(base, indices):
    """Keep calibration assignments fixed, including when retrieval misses."""
    assignment = {r["base_id"]: r["cell"] for r in base}
    if len(assignment) != len(base):
        raise ValueError("duplicate base IDs")
    counts = Counter()
    for r in build_rows("massive", base, indices, CFG["ks"], CFG["seed"]):
        b = r["base_id"]
        cell = assignment[b]
        if cell is not None and cell != f"{r['K']}/{r['composition']}":
            continue
        counts[b] += 1
        yield r
    if counts != {b: 1 if c is not None else len(CELLS) for b, c in assignment.items()}:
        raise ValueError("missing or duplicate assigned cells")


def encoded(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def build(cache, verify):
    LISTS.mkdir(exist_ok=True, parents=True)
    train, base, workers, labels, hashes = load_inputs(cache)
    ids = tuple(labels["ids"])
    texts = [r["text"] for r in base]
    vec = query_embeddings(labels["labels"] + texts, CFG["embedding"], PREP)
    if vec.shape != (len(ids) + len(texts), 1024) or not np.isfinite(vec).all():
        raise ValueError("unexpected BGE-M3 encoding")
    label_vec, query_vec = vec[: len(ids)], vec[len(ids) :]
    vectors = dict(zip(texts, query_vec, strict=True))
    indices = {
        "tfidf": RetrievalIndex.tfidf(ids, train),
        "bge": RetrievalIndex.dense(ids, label_vec, lambda xs: [vectors[x] for x in xs]),
    }
    rows = list(panel(base, indices))
    if len(rows) != 23575 or len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("incorrect number or identity of MASSIVE inputs")
    if verify:
        changed = [dict(r, gold=base[i - 1]["gold"]) for i, r in enumerate(base)]
        for a, b in zip(rows, panel(changed, indices), strict=True):
            keys = ("item_id", "ranked_options", "options", "retrieval_scores")
            if any(a[k] != b[k] for k in keys):
                raise ValueError("unexpected label dependence in retrieval")
    body = "".join(
        json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        for r in rows
    )
    data = gzip.compress(body.encode(), compresslevel=6, mtime=0)
    report = {
        "dataset": CFG["dataset"],
        "config": CFG,
        "n_rows": len(rows),
        "n_base": COUNTS,
        "n_index": len(train),
        "source_sha256": hashes,
        "rows_by_split": Counter(r["split"] for r in rows),
        "query_sha256": digest(query_vec.tobytes()),
        "embedding_sha256": digest(label_vec.tobytes()),
        "labels_sha256": digest(encoded(labels)),
        "sha256": digest(data),
        "worker_mapping_sha256": digest(encoded(workers)),
    }
    outputs = {
        LISTS / "massive_v1.jsonl.gz": data,
        LISTS / "massive_v1_labels.json": encoded(labels),
        LISTS / "massive_v1_report.json": encoded(report),
        PREP / "massive_workers.json": encoded(workers),
    }
    for p, value in outputs.items():
        if (verify or p.exists()) and p.read_bytes() != value:
            raise ValueError(f"{p}: changed, use another study version")
    for p, value in outputs.items():
        if not p.exists():
            with p.open("xb") as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(value)
    print("MASSIVE en-US", report["rows_by_split"], report["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify all outputs byte-for-byte")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub",
    )
    args = parser.parse_args()
    build(args.cache, args.verify)
