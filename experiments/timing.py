"""Reproducible, paired warm batch timings for the full-inventory study."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from cdm.models.request import DecisionRequest, read_rows

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "results/logits/_prep/full-v1"
PACK = "timing.jsonl.gz"
MANIFEST = "timing_manifest.json"
SEED = 20261229
N = 32
OUT = ROOT / "results/fullspace/timing"


def digest(body):
    return hashlib.sha256(body).hexdigest()


def select_ids(rows, dataset, size=N):
    ids = {r["base_id"] for r in rows if r["dataset"] == dataset and r["split"] == "test"}
    if len(ids) < size:
        raise ValueError(f"{dataset}: too few queries")
    return sorted(ids, key=lambda uid: digest(f"{SEED}|timing|{uid}".encode()))[:size]


def prepare():
    """Local only. Package the unmarked original choices in their original order."""
    from build_catalog import INSTRUCTION, KS, LISTS, load_panel

    rows, requests = load_panel()
    selected = {ds: select_ids(rows, ds) for ds in KS}
    full = {r["base_id"]: requests[r["item_id"]] for r in rows}
    groups = defaultdict(dict)
    for ds, ids in selected.items():
        groups[ds, "full", KS[ds]] = {base: full[base] for base in ids}
    sources = json.loads((PREP / "manifest.json").read_text())
    for name in ("clinc150", "banking77", "retrieval_v1", "massive_v1"):
        path = LISTS / f"{name}.jsonl.gz"
        mapping = LISTS / f"{name}_labels.json"
        if any(digest(f.read_bytes()) != sources["inputs"][f.name] for f in (path, mapping)):
            raise ValueError(f"unverified {name} source")
        data = json.loads(mapping.read_text())
        labels = dict(zip(data["ids"], data["labels"], strict=True))
        for r in read_rows(path):
            base = r["base_id"]
            ds = base.split(":")[0]
            if base not in selected[ds]:
                continue
            if r["split"] != "test" or r["text"] != full[base].state:
                raise ValueError("unpaired input")
            group = groups[ds, r["composition"], r["K"]]
            if base in group:
                raise ValueError("duplicate timing variant")
            group[base] = DecisionRequest(
                r["item_id"], r["text"], INSTRUCTION, tuple(labels[k] for k in r["options"]), None
            )
    body = []
    for (ds, kind, k), group in sorted(groups.items()):
        for b in selected[ds]:
            q = group[b]
            body.append(
                json.dumps(
                    dict(
                        dataset=ds,
                        composition=kind,
                        K=k,
                        base_id=b,
                        request=json.loads(q.to_json()),
                    ),
                    ensure_ascii=False,
                )
            )
    payload = gzip.compress(("\n".join(body) + "\n").encode(), mtime=0)
    info = {
        "seed": SEED,
        "n_rows": len(body),
        "selected_ids": selected,
        "source_sha256": sources["sha256"],
        "sha256": digest(payload),
    }
    for name, content in [
        (PACK, payload),
        (MANIFEST, (json.dumps(info, indent=2) + "\n").encode()),
    ]:
        p = PREP / name
        if p.exists() and p.read_bytes() != content:
            raise ValueError(f"changed {p.name}")
        if not p.exists():
            with p.open("xb") as f:
                p.chmod(0o600)
                f.write(content)
    load_package(PREP)
    print(info["sha256"], len(body), len(payload))


def load_package(root):
    info = json.loads((root / MANIFEST).read_text())
    payload = (root / PACK).read_bytes()
    if digest(payload) != info["sha256"] or info["seed"] != SEED:
        raise ValueError("invalid timing archive")
    groups = defaultdict(list)
    for r in map(json.loads, gzip.decompress(payload).splitlines()):
        ds, kind, k = r["dataset"], r["composition"], r["K"]
        group = groups[ds, kind, k]
        req = DecisionRequest.from_json(json.dumps(r["request"]))
        if (
            len(group) >= N
            or info["selected_ids"][ds][len(group)] != r["base_id"]
            or req.item_id != f"{r['base_id']}|K{k}|{kind}"
            or len(req.options) != k
            or req.gold_idx is not None
            or len(set(req.options)) != k
        ):
            raise ValueError("invalid timing input")
        group.append(req)
    expected = set()
    for ds, count in {"clinc150": 150, "banking77": 77, "massive": 60}.items():
        if len(set(info["selected_ids"][ds])) != N:
            raise ValueError("unpaired timing IDs")
        expected.add((ds, "full", count))
        methods = ["bge", "tfidf"] if ds == "massive" else ["bge", "tfidf", "random", "confusable"]
        expected.update((ds, m, k) for k in (5, 10, 20) for m in methods)
    if (
        set(groups) != expected
        or info["n_rows"] != N * len(groups)
        or any(len(group) != N for group in groups.values())
    ):
        raise ValueError("incomplete timing archive")
    return info, groups


def timing_stats(ns):
    ms = np.array(ns) / 1e6
    return {
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.quantile(ms, 0.95)),
        "mean_ms": float(ms.mean()),
    }


def benchmark(adapter, model, out_dir, device="cpu", batch_size=8, repeats=3, token_budget=32768):
    """Call on an already loaded adapter. Measures encoding and synchronized adapter.score."""
    import torch

    if batch_size < 1 or N % batch_size or repeats < 1 or token_budget < 1:
        raise ValueError("nonempty balanced batches required")
    target = Path(out_dir) / "timing.json"
    if target.exists():
        raise FileExistsError(target)
    family = getattr(adapter, "family", None)
    cuda = torch.device(device).type == "cuda"
    info, groups = load_package(PREP)

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    def run(batch):
        sync()
        start = perf_counter_ns()
        encoded = [adapter.encode(q) for q in batch]
        sync()
        t = perf_counter_ns()
        values = adapter.score(encoded, batch, token_budget)
        sync()
        end = perf_counter_ns()
        return encoded, values, (t - start, end - t)

    sync()
    overhead = []
    for _ in range(50):
        start = perf_counter_ns()
        sync()
        overhead.append(perf_counter_ns() - start)
    report = {
        "model": model,
        "family": family,
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if cuda else platform.machine(),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "batch_size": batch_size,
        "repeats": repeats,
        "token_budget": token_budget,
        "package_sha256": info["sha256"],
        "warmup_batches_per_group": 1,
        "timer_sync_overhead": timing_stats(overhead),
        "groups": [],
    }
    for (ds, kind, k), requests in groups.items():
        run(requests[:batch_size])
        samples = []
        tops = []
        ids = []
        for rep in range(repeats):
            for i in range(0, N, batch_size):
                batch = requests[i : i + batch_size]
                encoded, values, (enc, forward) = run(batch)
                lengths = []
                for e, z, q in zip(encoded, values, batch, strict=True):
                    if np.shape(z) != (k,) or not np.isfinite(z).all():
                        raise ValueError(f"{q.item_id}: invalid output")
                    tops.append(int(np.argmax(z)))
                    lengths.append(len(e.ids))
                    ids.append(digest(np.asarray(e.ids, dtype="<u4").tobytes()))
                samples.append(
                    dict(repeat=rep, start=i, encode_ns=enc, score_ns=forward, tokens=lengths)
                )
        if ids != ids[:N] * repeats:
            raise ValueError("tokenization changed between repeats")
        times = np.array([[r["encode_ns"], r["score_ns"]] for r in samples])
        lengths = [n for r in samples[: N // batch_size] for n in r["tokens"]]
        total = times.sum(axis=1)
        rate = float(N * repeats * 1e9 / total.sum())
        report["groups"].append(
            {
                "dataset": ds,
                "composition": kind,
                "K": k,
                "token_sha256": ids[:N],
                "argmax": tops[:N],
                "argmax_changes": int(np.sum(np.array(tops) != np.tile(tops[:N], repeats))),
                "tokens_mean": float(np.mean(lengths)),
                "tokens_max": max(lengths),
                "encode": timing_stats(times[:, 0]),
                "score": timing_stats(times[:, 1]),
                "total": timing_stats(total),
                "lists_per_s": rate,
                "ms_per_list": 1000 / rate,
                "usd_per_1000_at_hourly": {str(p): p * 1000 / (3600 * rate) for p in (1, 2.2, 3)},
                "batches": samples,
            }
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return report


def cached_vectors(texts, cfg):
    """Match the original query cache, without running a text encoder."""
    key = digest(json.dumps([texts, cfg["embedding"]], sort_keys=True).encode())
    return np.load(PREP.parent / f"retrieval_v1_{key}.npy")


def retrieval_indices():
    """Reconstruct local indices using the original builder's pinned sources and caches."""
    import yaml
    from huggingface_hub.constants import HF_HUB_CACHE

    import build_massive as massive
    import build_retrieval as pilot
    from cdm.data.retrieval import RetrievalIndex, disjoint_train

    hub = Path(HF_HUB_CACHE)
    bases = {ds: pilot.load_base(ds) for ds in pilot.CFG["datasets"]}
    texts = [r["text"] for batch in bases.values() for r in batch]
    vec = cached_vectors(texts, pilot.CFG)
    reference = json.loads((pilot.LISTS / "retrieval_v1_report.json").read_text())
    if digest(vec.tobytes()) != reference["query_sha256"]:
        raise ValueError("changed query cache")
    vectors = dict(zip(texts, vec, strict=True))
    for ds, base in bases.items():
        spec = yaml.safe_load((ROOT / f"configs/data/{ds}.yaml").read_text())
        data = json.loads((pilot.LISTS / f"{ds}_labels.json").read_text())
        ids = tuple(f"{ds}:{k}" for k in data["ids"])
        train, sha = pilot.train_inputs(spec, hub)
        embeddings = ROOT / f"artifacts/embeddings/{ds}_labels.npy"
        stats = reference["datasets"][ds]
        if (
            sha != stats["train_sha256"]
            or digest(embeddings.read_bytes()) != stats["embedding_sha256"]
        ):
            raise ValueError(f"{ds}: index inputs changed")
        clean = disjoint_train(train, [r["text"] for r in base])
        yield (
            ds,
            pilot.CFG["seed"],
            dict(zip(ids, data["labels"], strict=True)),
            {
                "tfidf": RetrievalIndex.tfidf(ids, clean),
                "bge": RetrievalIndex.dense(ids, np.load(embeddings), vectors_for(vectors)),
            },
        )
    train, base, _, labels, _ = massive.load_inputs(hub)
    ids = tuple(labels["ids"])
    texts = [r["text"] for r in base]
    embs = cached_vectors(labels["labels"] + texts, massive.CFG)
    index, vec = embs[: len(ids)], embs[len(ids) :]
    reference = json.loads((pilot.LISTS / "massive_v1_report.json").read_text())
    if (
        digest(vec.tobytes()) != reference["query_sha256"]
        or digest(index.tobytes()) != reference["embedding_sha256"]
    ):
        raise ValueError("MASSIVE embeddings changed")
    yield (
        "massive",
        massive.CFG["seed"],
        dict(zip(ids, labels["labels"], strict=True)),
        {
            "tfidf": RetrievalIndex.tfidf(ids, train),
            "bge": RetrievalIndex.dense(
                ids, index, vectors_for(dict(zip(texts, vec, strict=True)))
            ),
        },
    )


def vectors_for(vectors):
    return lambda texts: [vectors[q] for q in texts]


def time_retrieval(index, label_texts, seed, requests, k, batch_size, repeats):
    """Time one K in isolation and check every ordered answer text against the panel."""
    batches = []
    for rep in range(-1, repeats):
        for i in range(0, len(requests), batch_size):
            batch = requests[i : i + batch_size]
            texts = [q.state for q in batch]
            names = [q.item_id.split("|")[0] for q in batch]
            start = perf_counter_ns()
            ranked = index.retrieve_many(texts, k)
            middle = perf_counter_ns()
            options = [
                tuple(label_texts[o] for o in r.present(b, k, seed)["options"])
                for b, r in zip(names, ranked, strict=True)
            ]
            end = perf_counter_ns()
            if options != [q.options for q in batch]:
                raise ValueError(f"retrieval differs from timing inventory for {batch[0].item_id}")
            if rep >= 0:
                batches.append((middle - start, end - middle))
    t = np.array(batches)
    return {
        "batch_size": batch_size,
        "repeats": repeats,
        "queries": len(requests),
        "search": timing_stats(t[:, 0]),
        "present": timing_stats(t[:, 1]),
        "total": timing_stats(t.sum(axis=1)),
        "ms_per_query": float(t.sum() / 1e6 / (len(requests) * repeats)),
        "per_batch_ns": batches,
    }


def retrieval():
    info, groups = load_package(PREP)
    report = {
        "package_sha256": info["sha256"],
        "machine": platform.machine(),
        "numpy": np.__version__,
        "warmup_passes": 1,
        "bge_query_encoder_included": False,
        "tfidf_vectorization_included": True,
        "groups": [],
    }
    for ds, seed, label_texts, indices in retrieval_indices():
        for name, index in indices.items():
            for k in (5, 10, 20):
                times = time_retrieval(index, label_texts, seed, groups[ds, name, k], k, 8, 25)
                report["groups"].append(dict(dataset=ds, composition=name, K=k, **times))
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / "retrieval.json"
    file.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print(file)


def summarize(paths):
    """Export aggregate timings only. Keep item-level hashes and predictions private."""
    info, groups = load_package(PREP)
    for path in paths:
        run = json.loads(path.read_text())
        if run["package_sha256"] != info["sha256"]:
            raise ValueError(f"mismatched panel in {path}")
        expected = set(groups)
        records = []
        for group in run["groups"]:
            expected.remove((group["dataset"], group["composition"], group["K"]))
            n = run["batch_size"] * len(group["batches"])
            if n != N * run["repeats"] or len(group["argmax"]) != N:
                raise ValueError("unbalanced timing sample")
            total = sum(x["encode_ns"] + x["score_ns"] for x in group["batches"])
            if not np.isclose(group["lists_per_s"], n * 1e9 / total):
                raise ValueError("throughput does not match the recorded batches")
            records.append(
                {
                    **{
                        k: run[k]
                        for k in (
                            "model",
                            "family",
                            "device",
                            "hardware",
                            "torch",
                            "threads",
                            "batch_size",
                            "repeats",
                            "token_budget",
                            "package_sha256",
                        )
                    },
                    **{
                        k: group[k]
                        for k in (
                            "dataset",
                            "composition",
                            "K",
                            "tokens_mean",
                            "tokens_max",
                            "lists_per_s",
                            "ms_per_list",
                            "argmax_changes",
                        )
                    },
                    **{
                        f"{stage}_{stat}": v
                        for stage in ("encode", "score", "total")
                        for stat, v in group[stage].items()
                    },
                    **{
                        f"usd_1000_at_{p}_per_h": v
                        for p, v in group["usd_per_1000_at_hourly"].items()
                    },
                    "timer_sync_median_ms": run["timer_sync_overhead"]["median_ms"],
                }
            )
        if expected:
            raise ValueError("incomplete timing groups")
        OUT.mkdir(exist_ok=True, parents=True)
        dst = OUT / f"{run['model']}-{run['device']}.csv"
        with dst.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        print(dst)


def time_laya():
    import torch
    import yaml
    from huggingface_hub import snapshot_download

    from cdm.models.laya import LayaAdapter

    cfg = yaml.safe_load((ROOT / "configs/models/laya-421m.yaml").read_text())
    path = snapshot_download(
        cfg["hub_id"], revision=cfg["revision"], allow_patterns=cfg["allow_patterns"]
    )
    torch.set_num_threads(4)
    adapter = LayaAdapter.from_path(path, "cpu")
    adapter.head_max_len = 512
    benchmark(adapter, cfg["name"], OUT)
    summarize([OUT / "timing.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="Also time Laya on CPU")
    args = parser.parse_args()
    prepare()
    retrieval()
    if args.model:
        time_laya()
