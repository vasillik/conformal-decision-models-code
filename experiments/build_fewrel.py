"""Build and validate the paired FewRel panels locally. Use cached BGE-M3 on CPU."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from experiments.build_retrieval import digest, query_embeddings

from cdm.data.retrieval import RetrievalIndex, build_rows, normalized

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "results/logits/_prep/fewrel-v1"
SOURCE = PREP / "source"
LISTS = ROOT / "artifacts/lists"
CONFIG = ROOT / "configs/data/fewrel_v1.yaml"
CONFIG_SHA = "34b85cb68776101acd935e122af1a1c24bb49a75031ca408d5b04fe8520a6b16"
CFG = yaml.safe_load(CONFIG.read_text())
CELLS = [f"{k}/{method}" for k in CFG["ks"] for method in CFG["compositions"]]
ROLES_SHA = "57b54238bd81779f24a4c3890d294c9c8a182422c9721ab0b791d0b0c03a7916"
LABELS_SHA = "78665e38c5b357c03db411db6603ffec06c318a7da26b1b3f649b6f21d9bce86"


def role_cell(base_id):
    message = f"{CFG['seed']}/cell/{base_id}".encode()
    return CELLS[int(digest(message), 16) % len(CELLS)]


def roles():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    content = (SOURCE / "roles.jsonl").read_bytes()
    labels = (SOURCE / "labels.json").read_bytes()
    if (
        digest(content) != ROLES_SHA
        or digest(labels) != LABELS_SHA
        or manifest["revision"] != CFG["source_revision"]
        or manifest["seed"] != CFG["seed"]
        or manifest["cell_order"] != CELLS
    ):
        raise ValueError("Frozen source, labels, or assignment protocol changed")
    records = sorted(map(json.loads, content.splitlines()), key=lambda r: r["base_id"])
    names = json.loads(labels)
    for k in ("ids", "labels"):
        if len(set(names[k])) != CFG["relations"] or len(names[k]) != CFG["relations"]:
            raise ValueError(f"duplicate or missing {k}")
    expected = {(k, y): n for k, n in CFG["per_relation"].items() for y in names["ids"]}
    if Counter((r["split"], r["gold"]) for r in records) != expected:
        raise ValueError("Unexpected role counts")
    for keys in (
        [r["base_id"] for r in records],
        [r["cluster"] for r in records],
        [normalized(r["text"]) for r in records],
        [tuple(sorted([r["h_id"], r["t_id"]])) for r in records],
    ):
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate or overlapping groups")
    bank, base = [], []
    for row in records:
        if row["split"] == "index":
            bank.append((row["text"], row["gold"]))
            continue
        target = row["gold"].removeprefix("fewrel:")
        cell = role_cell(row["base_id"]) if row["split"] in ("cal", "risk") else None
        if cell != row.get("cell"):
            raise ValueError("Variant assigned after retrieval or changed")
        base.append(
            dict(
                base_id=row["base_id"], text=row["text"], gold=target, split=row["split"], cell=cell
            )
        )
    return names, bank, base


def matrices(names, train, base, emb):
    ids = tuple(names["ids"])
    if (
        emb.shape != (len(ids) + len(base), 1024)
        or emb.dtype != np.float32
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Invalid BGE-M3 shape or values")
    if not np.allclose(np.linalg.norm(emb, axis=1), 1, atol=2e-6):
        raise ValueError("Unnormalized BGE vectors")
    texts = [r["text"] for r in base]
    by_text = dict(zip(texts, emb[len(ids) :], strict=True))
    return {
        "tfidf": RetrievalIndex.tfidf(ids, train),
        "bge": RetrievalIndex.dense(ids, emb[: len(ids)], lambda xs: [by_text[t] for t in xs]),
    }


def panel(base, indices):
    cells = {r["base_id"]: r["cell"] for r in base}
    if len(cells) != len(base):
        raise ValueError("duplicate request")
    for row in build_rows("fewrel", base, indices, CFG["ks"], CFG["seed"]):
        assigned = cells[row["base_id"]]
        if assigned is None or assigned == f"{row['K']}/{row['composition']}":
            yield row


def verify_gold_blind(base, indices, rows):
    """Repeat ranking with permuted evaluation targets, retaining the fitting index."""
    rotated = [dict(r, gold=base[i - 1]["gold"]) for i, r in enumerate(base)]
    hidden = ("item_id", "text", "options", "ranked_options", "retrieval_scores", "split")
    for original, alternative in zip(rows, panel(rotated, indices), strict=True):
        if any(original[k] != alternative[k] for k in hidden):
            raise ValueError("List construction depends on a target")


def freeze(path, body, verify):
    if path.exists() or verify:
        if path.read_bytes() != body:
            raise ValueError(f"{path.name} changed, use a separate study version")
        return
    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(body)


def build(verify=False):
    if digest(CONFIG.read_bytes()) != CONFIG_SHA:
        raise ValueError("FewRel configuration changed")
    names, train, base = roles()
    texts = names["labels"] + [r["text"] for r in base]
    vectors = query_embeddings(texts, CFG["embedding"], PREP / "cache")
    indices = matrices(names, train, base, vectors)
    rows = list(panel(base, indices))
    counts = Counter(r["split"] for r in rows)
    if (
        counts != {"fit": 3072, "cal": 1920, "risk": 1024, "test": 17664}
        or len({r["item_id"] for r in rows}) != 23680
    ):
        raise ValueError(f"Panel incomplete: {counts}")
    verify_gold_blind(base, indices, rows)
    stream = io.BytesIO()
    np.save(stream, vectors, allow_pickle=False)
    freeze(PREP / "embeddings.npy", stream.getvalue(), verify)
    labels = (SOURCE / "labels.json").read_bytes()
    encoded = "".join(
        json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        for r in rows
    ).encode()
    data = gzip.compress(encoded, compresslevel=6, mtime=0)
    report = {
        "dataset": CFG["dataset"],
        "config": CFG,
        "n_index": len(train),
        "n_rows": len(rows),
        "n_base": Counter(r["split"] for r in base),
        "rows_by_split": counts,
        "sha256": digest(data),
        "plain_sha256": digest(encoded),
        "labels_sha256": digest(labels),
        "roles_sha256": ROLES_SHA,
        "config_sha256": CONFIG_SHA,
        "vectors_sha256": digest(stream.getvalue()),
        "source_revision": CFG["source_revision"],
        "vectors_order": "catalog label order followed by non-index requests in ascending base_id",
        "gold_blind_check": True,
    }
    LISTS.mkdir(exist_ok=True, parents=True)
    for ext, body in [
        (".jsonl.gz", data),
        ("_labels.json", labels),
        (
            "_report.json",
            (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
        ),
    ]:
        freeze(LISTS / f"fewrel_v1{ext}", body, verify)
    print("Verified", len(rows), "lists", counts, report["sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    build(cli.parse_args().verify)
