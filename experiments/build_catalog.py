"""One full inventory per frozen request. Run with python experiments/build_catalog.py."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from cdm.models.request import DecisionRequest, read_rows

ROOT = Path(__file__).resolve().parents[1]
LISTS = ROOT / "artifacts/lists"
OUT = ROOT / "results/logits/_prep/full-v1"
SEED = 20261229
KS = {"clinc150": 150, "banking77": 77, "massive": 60}
INSTRUCTION = "Which intent does this request express?"
COUNTS = {
    "clinc150": {"fit": 500, "cal": 1500, "test": 2500},
    "banking77": {"fit": 299, "cal": 1200, "test": 1580, "excluded": 1},
    "massive": {"fit": 500, "cal": 2001, "risk": 1000, "test": 2929},
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def as_json(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def catalog_order(base_id, catalog, seed=SEED):
    """Use a stable, per-request PCG64 stream. The function has no target input."""
    key = hashlib.sha256(f"{seed}|{base_id}|full".encode()).digest()[:16]
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(key, "big")))
    return [catalog[i] for i in rng.permutation(len(catalog))]


def make_row(base_id, dataset, text, split, gold, catalog):
    options = catalog_order(base_id, catalog)
    k = len(options)
    return dict(
        item_id=f"{base_id}|K{k}|full",
        base_id=base_id,
        dataset=dataset,
        text=text,
        split=split,
        K=k,
        composition="full",
        options=options,
        gold=gold,
        gold_idx=options.index(gold),
        gold_in_list=True,
    )


def as_request(row, display):
    return DecisionRequest(
        row["item_id"], row["text"], INSTRUCTION, tuple(display[o] for o in row["options"]), None
    )


def join_sources():
    hashes, controlled, base, display = {}, {}, {}, {}
    for name in ("clinc150", "banking77", "retrieval_v1", "massive_v1"):
        path = LISTS / f"{name}.jsonl.gz"
        labels = LISTS / f"{name}_labels.json"
        report = json.loads((LISTS / f"{name}_report.json").read_text())
        spec = ROOT / f"configs/data/{name}.yaml"
        for p in (path, labels, spec):
            hashes[p.name] = digest(p.read_bytes())
        if (
            report["sha256"] != hashes[path.name]
            or yaml.safe_load(spec.read_text())["instruction"] != INSTRUCTION
        ):
            raise ValueError(f"{name}: source bytes or instruction changed")
        data = json.loads(labels.read_text())
        mapping = dict(zip(data["ids"], data["labels"], strict=True))
        if len(mapping) != len(data["ids"]):
            raise ValueError("duplicate label ID")
        if name in KS:
            display.update({f"{name}:{key}": v for key, v in mapping.items()})
        elif hashes[labels.name] != report["labels_sha256"]:
            raise ValueError("label metadata mismatch")
        elif name == "retrieval_v1":
            if list(mapping.items()) != list(display.items()):
                raise ValueError("controlled and retrieved catalogs differ")
        else:
            display.update(mapping)
        for r in read_rows(path):
            b = r["base_id"]
            ds = b.split(":")[0]
            if ds != r.get("dataset", name) or r.get("instruction", INSTRUCTION) != INSTRUCTION:
                raise ValueError(f"{b}: wrong source or instruction")
            idx = r["options"].index(r["gold"]) if r["gold"] in r["options"] else None
            if idx != r["gold_idx"] or r["gold"] not in mapping:
                raise ValueError(f"{b}: inconsistent label")
            values = (ds, r["text"], r["split"], r["gold"])
            if name in KS:
                role = (
                    "excluded" if b == "banking77:test:1461" and r["split"] == "fit" else r["split"]
                )
                values = (ds, r["text"], role, f"{name}:{r['gold']}")
                target = controlled
            else:
                target = base
            if target.setdefault(b, values) != values:
                raise ValueError(f"{b}: inconsistent variants")
    if controlled != {b: v for b, v in base.items() if v[0] != "massive"}:
        raise ValueError("controlled and retrieved IDs, texts, labels or roles differ")
    roles = OUT.parent / "holdout-v1/roles.jsonl"
    hashes[roles.name] = digest(roles.read_bytes())
    spec = yaml.safe_load((ROOT / "configs/data/massive_v1.yaml").read_text())
    if hashes[roles.name] != spec["roles_sha256"]:
        raise ValueError("MASSIVE roles changed")
    expected = {
        r["base_id"]: (r["role"], r["text_sha256"])
        for r in read_rows(roles)
        if r["role"] in COUNTS["massive"]
    }
    actual = {b: (v[2], digest(v[1].encode())) for b, v in base.items() if v[0] == "massive"}
    if actual != expected:
        raise ValueError("MASSIVE texts or roles differ")
    return base, display, hashes


def catalogs(display):
    result = {ds: tuple(x for x in display if x.startswith(ds + ":")) for ds in KS}
    if len(display) != sum(KS.values()) or any(
        len(ids) != KS[ds] or len({display[x] for x in ids}) != KS[ds] for ds, ids in result.items()
    ):
        raise ValueError("ambiguous or missing catalog entry")
    return result


def build():
    base, display, hashes = join_sources()
    inventories = catalogs(display)
    counts = {ds: Counter(v[2] for v in base.values() if v[0] == ds) for ds in KS}
    if counts != COUNTS:
        raise ValueError(f"unexpected request counts: {counts}")
    rows = [make_row(b, *v, inventories[v[0]]) for b, v in base.items()]
    rows.sort(key=lambda r: r["item_id"])
    plain = "".join(
        json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n" for r in rows
    ).encode()
    labels = as_json(dict(ids=list(display), labels=list(display.values())))
    data = gzip.compress(plain, mtime=0, compresslevel=3)
    metadata = dict(
        seed=SEED,
        order="PCG64 with first 16 SHA256 bytes of seed|base_id|full, big-endian",
        ks=KS,
        instruction=INSTRUCTION,
        n_rows=len(rows),
        counts=counts,
        inputs=hashes,
        sha256=digest(data),
        plain_sha256=digest(plain),
        labels_sha256=digest(labels),
    )
    files = {"panel.jsonl.gz": data, "labels.json": labels, "manifest.json": as_json(metadata)}
    OUT.mkdir(parents=True, mode=0o700, exist_ok=True)
    for name, content in files.items():
        p = OUT / name
        if p.exists() and p.read_bytes() != content:
            raise ValueError(f"frozen {p.name} differs, create a new panel version")
    for name, content in files.items():
        p = OUT / name
        if not p.exists():
            with p.open("xb") as f:
                p.chmod(0o600)
                f.write(content)
    return metadata


def load_panel():
    """Read the private frozen panel. Evaluation labels stay outside the requests."""
    info = json.loads((OUT / "manifest.json").read_text())
    path = OUT / "panel.jsonl.gz"
    labels = (OUT / "labels.json").read_bytes()
    if (
        digest(path.read_bytes()) != info["sha256"]
        or digest(labels) != info["labels_sha256"]
        or info["seed"] != SEED
        or info["counts"] != COUNTS
        or info["ks"] != KS
        or info["n_rows"] != 14010
        or info["instruction"] != INSTRUCTION
    ):
        raise ValueError("invalid full panel manifest or data")
    raw = json.loads(labels)
    display = dict(zip(raw["ids"], raw["labels"], strict=True))
    inventories = catalogs(display)
    rows = list(read_rows(path))
    requests = {}
    for r in rows:
        opts = r["options"]
        ds, b = r["dataset"], r["base_id"]
        if (
            ds not in KS
            or opts != catalog_order(b, inventories[ds])
            or type(r["gold_idx"]) is not int
            or not 0 <= r["gold_idx"] < KS[ds]
            or opts[r["gold_idx"]] != r["gold"]
            or r["K"] != KS[ds]
            or not r["gold_in_list"]
            or r["composition"] != "full"
            or r["item_id"] != f"{b}|K{KS[ds]}|full"
            or not b.startswith(ds + ":")
        ):
            raise ValueError(f"{b}: invalid full panel row")
        requests[r["item_id"]] = as_request(r, display)
    counts = {ds: Counter(r["split"] for r in rows if r["dataset"] == ds) for ds in KS}
    if len(requests) != len(rows) or counts != COUNTS or list(requests) != sorted(requests):
        raise ValueError("incomplete or unsorted full panel")
    return rows, requests


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
    load_panel()
