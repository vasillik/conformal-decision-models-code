"""Freeze optional CPU-only order and content controls. No model outputs are read."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from cdm.data.lists import cosine_similarity, neighbour_order
from cdm.models.request import DecisionRequest, read_rows

ROOT = Path(__file__).resolve().parents[1]
LISTS = ROOT / "artifacts/lists"
SEED = 20261223


def priority(key):
    return hashlib.sha256(f"{SEED}/{key}".encode()).hexdigest()


def rng(key):
    return np.random.default_rng(int(priority(key), 16))


def ordered(group, stream):
    return sorted(group, key=lambda x: priority(f"{stream}/{x}"))


def probe(r, kind, options, text, gold, donor=None):
    if len(set(options)) != len(options) or len(options) != r["K"]:
        raise ValueError("invalid options")
    if donor is not None and (gold == r["gold"] or donor == r["base_id"] or text == r["text"]):
        raise ValueError("invalid donor")
    return dict(
        item_id=f"{r['item_id']}|{kind}",
        base_id=r["base_id"],
        archive_id=r["item_id"],
        split="test",
        K=r["K"],
        composition=r["composition"],
        intervention=kind,
        options=options,
        text=text,
        gold=gold,
        gold_idx=options.index(gold) if gold in options else None,
        probe_intent=r["gold"],
        donor_base_id=donor,
        aps_key=priority("aps/" + r["base_id"] + "/" + str(r["K"])),
    )


def permutations(r):
    opts = r["options"]
    seen = {tuple(opts)}
    stream = rng("perm/" + r["item_id"])
    while len(seen) < 4:
        variant = tuple(stream.permutation(opts).tolist())
        if variant in seen:
            continue
        seen.add(variant)
        yield probe(r, f"perm{len(seen) - 1}", list(variant), r["text"], r["gold"])


def wider(r, neighbours):
    b = r["base_id"]
    pool = neighbours[r["gold"]][:38]
    opts = rng("pool/" + b).choice(pool, 19, replace=False).tolist()
    opts.append(r["gold"])
    return rng("position/" + b).permutation(opts).tolist()


def lookup(fit, test):
    """Expected accuracy from unordered options. Uniform over tied winners or unknown keys."""
    frequencies = defaultdict(Counter)
    for opts, label in fit:
        frequencies[tuple(sorted(opts))][label] += 1
    matches, score = 0, 0.0
    for opts, label in test:
        votes = frequencies.get(tuple(sorted(opts)))
        if not votes:
            score += (label in opts) / len(opts)
        else:
            matches += 1
            top = max(votes.values())
            score += (votes[label] == top) / sum(v == top for v in votes.values())
    return {"known": matches, "n": len(test), "expected": round(score / len(test), 6)}


def panels(ds):
    src = ROOT / "artifacts"
    labels_path = src / f"lists/{ds}_labels.json"
    labels = json.loads(labels_path.read_text())
    emb_path = src / f"embeddings/{ds}_labels.npy"
    if json.loads(emb_path.with_suffix(".json").read_text())["labels"] != labels["labels"]:
        raise ValueError("stale embeddings")
    sim = cosine_similarity(np.load(emb_path).astype(float))
    names = np.array(labels["ids"])
    neighbours = dict(zip(names, names[neighbour_order(sim)].tolist(), strict=True))
    data_path = src / f"lists/{ds}.jsonl.gz"
    with gzip.open(data_path) as f:
        rows = list(map(json.loads, f))
    test = defaultdict(list)
    by_intent = defaultdict(list)
    nonfit = {r["text"].strip().casefold() for r in rows if r["split"] != "fit"}
    nearest = {}
    fit = []
    for r in rows:
        if r["split"] == "test":
            test[r["base_id"]].append(r)
        if r["K"] != 20 or r["composition"] != "confusable":
            continue
        if set(r["options"]) != {r["gold"], *neighbours[r["gold"]][:19]}:
            raise ValueError("archived nearest list does not match label vectors")
        if r["split"] == "test":
            nearest[r["base_id"]] = r
            by_intent[r["gold"]].append(r["base_id"])
        if r["split"] == "fit" and r["text"].strip().casefold() not in nonfit:
            fit.append(r)
    perm_ids = ordered(test, "order")[:100]
    order = [z for b in perm_ids for r in test[b] for z in permutations(r)]
    anchor = ordered(names.tolist(), ds + "/center")[0]
    menu = rng(ds + "/menu").permutation([anchor, *neighbours[anchor][:19]]).tolist()
    sample = [b for x in menu for b in ordered(by_intent[x], "sample")[:5]]
    if Counter(nearest[b]["gold"] for b in sample) != Counter({x: 5 for x in menu}):
        raise ValueError("need five test queries for each menu label")
    donors = {x: set(by_intent[x]) - set(sample) for x in menu}
    inputs = []
    for b in sample:
        r = nearest[b]
        original = r["options"]
        broad = wider(r, neighbours)
        heads = (set(original) & set(menu) & set(broad)) - {r["gold"]}
        if not heads:
            heads = (set(original) & set(menu)) - {r["gold"]}
        target = ordered(heads, "donor-intent/" + b)[0]
        donor = nearest[ordered(donors[target], "donor-text/" + b)[0]]
        for kind, opts in [("nearest", original), ("wider", broad), ("menu", menu)]:
            if kind != "nearest":
                inputs.append(probe(r, kind, opts, r["text"], r["gold"]))
            inputs.append(probe(r, kind + "-mask", opts, "[MASKED]", None))
            inputs.append(
                probe(r, kind + "-swap", opts, donor["text"], donor["gold"], donor["base_id"])
            )
    if len(order) != 1800 or len(inputs) != 800:
        raise ValueError("unexpected panel sizes")
    if len({r["item_id"] for r in order + inputs}) != 2600:
        raise ValueError("duplicate item ID")
    return order + inputs


def load_controls():
    """Rebuild the original and modified test examples before any model calls."""
    rows, requests = {}, {}
    for ds in ("clinc150", "banking77"):
        instruction = yaml.safe_load((ROOT / f"configs/data/{ds}.yaml").read_text())["instruction"]
        mapping = json.loads((LISTS / f"{ds}_labels.json").read_text())
        labels = dict(zip(mapping["ids"], mapping["labels"], strict=True))
        items = {
            r["item_id"]: r for r in read_rows(LISTS / f"{ds}.jsonl.gz") if r["split"] == "test"
        }
        for r in panels(ds):
            key = r["archive_id"]
            orig = items[key]
            if key not in rows:
                rows[key] = dict(
                    orig,
                    dataset=ds,
                    instruction=instruction,
                    intervention="original",
                    archive_id=key,
                    probe_intent=orig["gold"],
                    aps_key=priority("aps/" + orig["base_id"] + "/" + str(orig["K"])),
                    donor_base_id=None,
                )
            rows[r["item_id"]] = dict(r, dataset=ds, instruction=instruction)
        for uid, r in rows.items():
            if r["dataset"] == ds:
                options = tuple(labels[k] for k in r["options"])
                requests[uid] = DecisionRequest(uid, r["text"], instruction, options, None)
    if len(rows) != 6584 or len(requests) != len(rows):
        raise ValueError("Incomplete Laya control panel")
    return [rows[k] for k in sorted(rows)], requests


def list_only():
    """Count ties fractionally. Predict uniformly when the unordered list is unseen."""
    out = []
    for task in ("clinc150", "banking77", "retrieval_v1"):
        rows = list(read_rows(LISTS / f"{task}.jsonl.gz"))
        nonfit = {r["text"].strip().casefold() for r in rows if r["split"] != "fit"}
        samples = defaultdict(lambda: {"fit": [], "test": []})
        for row in rows:
            part = row["split"]
            if part not in ("fit", "test"):
                continue
            if part == "fit" and (
                row["gold_idx"] is None or row["text"].strip().casefold() in nonfit
            ):
                continue
            ds = row.get("dataset", task)
            method = row["composition"] if task == "retrieval_v1" else "controlled"
            samples[ds, method, row["K"]][part].append(row)
        for (ds, _method, k), group in sorted(samples.items()):
            fit = [(r["options"], r["gold"]) for r in group["fit"]]
            for gen in sorted({r["composition"] for r in group["test"]}):
                test = [(r["options"], r["gold"]) for r in group["test"] if r["composition"] == gen]
                out.append(dict(dataset=ds, generator=gen, k=k, **lookup(fit, test)))
    return out
