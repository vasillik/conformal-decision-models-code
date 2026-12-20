"""Build both query-based shortlists using pinned, locally cached inputs.

From the repository root run .venv/bin/python experiments/build_retrieval.py.
The default output is artifacts/lists/retrieval_v1*. No model downloads.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from cdm.data.retrieval import RetrievalIndex, build_rows, disjoint_train, normalized
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]
LISTS = ROOT / "artifacts/lists"
CFG = yaml.safe_load((ROOT / "configs/data/retrieval_v1.yaml").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def query_embeddings(texts, spec, cache):
    """Key the private cache by the ordered input texts and fixed encoder configuration."""
    key = digest(json.dumps([texts, spec], sort_keys=True).encode())
    path = cache / f"retrieval_v1_{key}.npy"
    if not path.exists():
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(spec["threads"])
        encoder = SentenceTransformer(
            spec["model"], revision=spec["revision"], device="cpu", local_files_only=True
        )
        emb = encoder.encode(
            texts, batch_size=spec["batch_size"], normalize_embeddings=True, show_progress_bar=True
        )
        cache.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".partial.npy")
        np.save(temp, emb.astype(np.float32))
        temp.replace(path)
    return np.load(path)


def load_base(dataset):
    path = LISTS / f"{dataset}.jsonl.gz"
    report = json.loads((LISTS / f"{dataset}_report.json").read_text())
    if digest(path.read_bytes()) != report["sha256"]:
        raise ValueError(f"{dataset}: archived inputs changed")
    table = {}
    for row in read_rows(path):
        record = {k: row[k] for k in ("base_id", "text", "split", "gold")}
        if table.setdefault(record["base_id"], record) != record:
            raise ValueError(f"{dataset}: inconsistent variants")
    if Counter(r["split"] for r in table.values()) != report["n_base"]:
        raise ValueError(f"{dataset}: split counts changed")
    # Keep evaluation IDs identical to the legacy pilot and drop from fit only.
    nonfit = {normalized(r["text"]) for r in table.values() if r["split"] != "fit"}
    for row in table.values():
        if row["split"] == "fit" and normalized(row["text"]) in nonfit:
            row["split"] = "excluded"
    active = [normalized(r["text"]) for r in table.values() if r["split"] != "excluded"]
    if len(set(active)) != len(active):
        raise ValueError(f"{dataset}: duplicate texts in active splits")
    return list(table.values())


def train_inputs(cfg, cache):
    ds = cfg["dataset"]
    revision = (
        cache / ("datasets--" + cfg["hf_id"].replace("/", "--")) / "snapshots" / cfg["hf_revision"]
    )
    path = revision / cfg.get("hf_config", "data") / "train-00000-of-00001.parquet"
    table = pq.read_table(path)
    key = "intent" if ds == "clinc150" else "label"
    names = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"][key]["names"]
    train = [
        (r["text"], f"{ds}:{names[r[key]]}")
        for r in table.to_pylist()
        if names[r[key]] not in cfg.get("exclude_labels", [])
    ]
    return train, digest(path.read_bytes())


def audit_retrieval(ds, base, indices, rows, ids, label_vectors):
    """Shuffle evaluation targets and rebuild. No prediction field may depend on them."""
    rng = np.random.default_rng([CFG["seed"], 3])
    shuffled = [
        dict(r, gold=y)
        for r, y in zip(base, rng.permutation([r["gold"] for r in base]), strict=True)
    ]
    retry = build_rows(ds, shuffled, indices, CFG["ks"], CFG["seed"])
    for a, b in zip(rows, retry, strict=True):
        for key in ("item_id", "options", "ranked_options", "retrieval_scores"):
            if a[key] != b[key]:
                raise ValueError(f"{ds}: {key} depends on evaluation gold")
    result = {
        "checked_rows": len(rows),
        "changed_targets": sum(a["gold"] != b["gold"] for a, b in zip(base, shuffled, strict=True)),
        "changed_retrievals": 0,
    }
    # Keep one gap per request, as the first two scores coincide at every K.
    positions = {x: i for i, x in enumerate(ids)}
    matrix = label_vectors.astype(float)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    sim = matrix @ matrix.T
    for name in indices:
        sample = [r for r in rows if r["composition"] == name]
        cutoff = float(
            np.median(
                [
                    r["retrieval_scores"][0] - r["retrieval_scores"][1]
                    for r in sample
                    if r["split"] == "fit" and r["K"] == min(CFG["ks"])
                ]
            )
        )
        cells = {}
        for k in CFG["ks"]:
            test = [r for r in sample if r["split"] == "test" and r["K"] == k]
            arr = np.array([[positions[o] for o in r["ranked_options"]] for r in test])
            i, j = np.triu_indices(k, 1)
            mean_sim = sim[arr[:, i], arr[:, j]].mean(axis=1)
            gaps = np.array([r["retrieval_scores"][0] - r["retrieval_scores"][1] for r in test])
            high = gaps > cutoff
            hits = np.array([r["gold_in_list"] for r in test])
            cells[k] = {
                "mean_pair_cosine": float(mean_sim.mean()),
                "low_n": int((~high).sum()),
                "low_hits": int(hits[~high].sum()),
                "high_n": int(high.sum()),
                "high_hits": int(hits[high].sum()),
            }
        result[name] = {"fit_gap_median": cutoff, "test": cells}
    return result


def make_dataset(ds, base, vector_for, cache, labels, verify):
    cfg = yaml.safe_load((ROOT / f"configs/data/{ds}.yaml").read_text())
    if cfg["instruction"] != CFG["instruction"]:
        raise ValueError(f"{ds}: instruction differs from the pilot")
    space = json.loads((LISTS / f"{ds}_labels.json").read_text())
    ids = tuple(f"{ds}:{label}" for label in space["ids"])
    labels["ids"].extend(ids)
    labels["labels"].extend(space["labels"])
    embedding_path = ROOT / f"artifacts/embeddings/{ds}_labels.npy"
    meta = json.loads(embedding_path.with_suffix(".json").read_text())
    if (
        any(meta[k] != CFG["embedding"][k] for k in ("model", "revision"))
        or meta["labels"] != space["labels"]
    ):
        raise ValueError(f"{ds}: embedding metadata mismatch")
    train, train_sha = train_inputs(cfg, cache)
    usable = disjoint_train(train, [r["text"] for r in base])
    indices = {
        "tfidf": RetrievalIndex.tfidf(ids, usable),
        "bge": RetrievalIndex.dense(
            ids, np.load(embedding_path), lambda xs: [vector_for[x] for x in xs]
        ),
    }
    if list(indices) != CFG["compositions"]:
        raise ValueError("unexpected retrieval generators")
    rows = list(build_rows(ds, base, indices, CFG["ks"], CFG["seed"]))
    if verify:
        audit = audit_retrieval(ds, base, indices, rows, ids, np.load(embedding_path))
        print(ds, json.dumps(audit, allow_nan=False))
    hits = Counter()
    for r in rows:
        key = f"{r['split']}/{r['composition']}"
        hits[f"{key}/K{r['K']}"] += int(r["gold_in_list"])
        if r["K"] == min(CFG["ks"]):
            hits[f"{key}/K1"] += int(r["ranked_options"][0] == r["gold"])
    return rows, {
        "n_base": Counter(r["split"] for r in base),
        "excluded": [r["base_id"] for r in base if r["split"] == "excluded"],
        "train_total": len(train),
        "train_used": len(usable),
        "hf_revision": cfg["hf_revision"],
        "train_sha256": train_sha,
        "embedding_sha256": digest(embedding_path.read_bytes()),
        "hits": hits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=LISTS)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild privately, audit targets and compare to original artifacts.",
    )
    args = parser.parse_args()
    if args.verify:
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp), args.cache, True)
            for ext in (".jsonl.gz", "_labels.json", "_report.json"):
                name = CFG["dataset"] + ext
                if (Path(tmp) / name).read_bytes() != (args.out_dir / name).read_bytes():
                    raise ValueError(f"{name}: rebuilt artifact differs")
            print("Rebuild is byte-identical.")
    else:
        build(args.out_dir, args.cache, False)


def build(out_dir, cache, verify):
    bases = {ds: load_base(ds) for ds in CFG["datasets"]}
    texts = [r["text"] for base in bases.values() for r in base]
    vectors = query_embeddings(texts, CFG["embedding"], ROOT / "results/logits/_prep")
    vector_for = dict(zip(texts, vectors, strict=True))
    labels = {"ids": [], "labels": []}
    dataset = CFG["dataset"]
    out_dir.mkdir(exist_ok=True, parents=True)
    path = out_dir / f"{dataset}.jsonl.gz"
    temp = path.with_suffix(".partial")
    report = {
        "dataset": dataset,
        "n_rows": 0,
        "datasets": {},
        "query_sha256": digest(vectors.tobytes()),
        "config": CFG,
    }
    with (
        temp.open("wb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0, compresslevel=6) as out,
    ):
        for ds, base in bases.items():
            rows, summary = make_dataset(ds, base, vector_for, cache, labels, verify)
            for row in rows:
                out.write(
                    (
                        json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                        + "\n"
                    ).encode()
                )
            report["datasets"][ds] = summary
            report["n_rows"] += len(rows)
            print(
                ds,
                summary["n_base"],
                {k: v for k, v in summary["hits"].items() if k.startswith("test/")},
            )
    report["sha256"] = digest(temp.read_bytes())
    label_file = out_dir / f"{dataset}_labels.json"
    label_file.write_text(json.dumps(labels, indent=2) + "\n")
    report["labels_sha256"] = digest(label_file.read_bytes())
    (out_dir / f"{dataset}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(path)
    print(path, report["n_rows"], report["sha256"])


if __name__ == "__main__":
    main()
