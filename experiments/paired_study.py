"""Regenerate the revised manuscript's estimates from CUDA shards on CPU."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from cdm.analysis.paired import SEED, Draw, K, Scores, grouping_codes
from cdm.conformal.scores import Probs, label_scores
from cdm.data.lists import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/paired"
MODELS = ["kev-27b", "glide-27b", "clef", "qwen3.8-27b"]

REPS = 200


def load_lists(dataset):
    path = ROOT / f"artifacts/lists/{dataset}.jsonl.gz"
    with gzip.open(path) as f:
        rows = sorted(
            map(json.loads, f),
            key=lambda r: (r["base_id"], r["K"], r["composition"] == "confusable"),
        )
    assert len({r["item_id"] for r in rows}) == len(rows)
    for i, r in enumerate(rows):
        ref = rows[6 * (i // 6)]
        assert r["base_id"] == ref["base_id"] and r["split"] == ref["split"]
        assert r["K"] == K[i % 6] and r["composition"] == ("random", "confusable")[i % 2]
    return rows


def controls(dataset, rows):
    """Fit-only median thresholds and lookup. Drop a duplicate from fit, never from test."""
    label_map = json.loads((ROOT / f"artifacts/lists/{dataset}_labels.json").read_text())
    path = ROOT / f"artifacts/embeddings/{dataset}_labels.npy"
    assert json.loads(path.with_suffix(".json").read_text())["labels"] == label_map["labels"]
    sim = cosine_similarity(np.load(path).astype(float))
    pos = {k: i for i, k in enumerate(label_map["ids"])}
    text = {r["text"].strip().casefold() for r in rows if r["split"] != "fit"}
    lookup = defaultdict(Counter)
    means = defaultdict(list)
    values = []
    for r in rows:
        opts = sorted(r["options"])
        idx = [pos[k] for k in opts]
        k = len(opts)
        value = (sim[np.ix_(idx, idx)].sum() - k) / (k * (k - 1))
        if r["split"] == "fit":
            if r["text"].strip().casefold() not in text:
                lookup[tuple(opts)][r["gold"]] += 1
                means[k].append(value)
        else:
            values.append(value)
    medians = [np.median(means[k]) for k in K]
    proxy = np.array(values).reshape(-1, 6) > medians
    acc = []
    for r in rows:
        if r["split"] == "test":
            hist = lookup[tuple(sorted(r["options"]))]
            winners = [k for k, v in hist.items() if v == max(hist.values())]
            acc.append((r["gold"] in winners) / len(winners) if winners else 1 / r["K"])
    return proxy, {
        "median": medians,
        "fit_n": len(means[5]) // 2,
        "lookup": np.mean(np.reshape(acc, (-1, 6)), axis=0).tolist(),
        "proxy_high": proxy.mean(axis=0).tolist(),
    }


def load_model(dataset, model, rows):
    path = ROOT / f"results/logits/{model}/{dataset}"
    files = sorted(path.glob("shard_*.parquet"))
    run = json.loads((path / "run.json").read_text())
    cols = [
        "item_id",
        "split",
        "base_id",
        "option_ids",
        "gold_idx",
        "K",
        "logits",
        "hf_revision",
        "model",
    ]
    table = pq.read_table(files, columns=cols).to_pylist()
    scores = {r["item_id"]: r for r in table}
    assert len(scores) == len(table) == len(rows) == run["n_rows"]
    z = []
    for r in rows:
        s = scores[r["item_id"]]
        assert all(r[key] == s[key] for key in ["split", "base_id", "gold_idx", "K"])
        assert s["option_ids"] == r["options"] and s["model"] == model
        assert s["hf_revision"] == run["hf_revision"]
        assert len(s["logits"]) == r["K"] and np.isfinite(s["logits"]).all()
        if r["split"] != "fit":
            z.append(s["logits"])
    run["shards_sha256"] = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    return z, run


def summarize(series):
    """Retain the minimum of each draw as well as each cell's distribution."""
    out = {}
    for key in series[0]:
        mat = np.array([s[key] for s in series])
        if key == "coverage":
            out["minimum"] = stats(mat[:, :6].min(axis=1))
            out["gap20"] = stats(mat[:, 4] - mat[:, 5])
            out["growth"] = stats(mat[:, 0] - mat[:, 4])
        out[key] = stats(mat)
    return out


def stats(mat):
    return {
        "mean": np.nanmean(mat, axis=0).tolist(),
        "p05": np.nanquantile(mat, 0.05, axis=0).tolist(),
        "p95": np.nanquantile(mat, 0.95, axis=0).tolist(),
        "defined": np.isfinite(mat).sum(axis=0).tolist(),
    }


def experiment(p, gold, draws, groups, sensitivity):
    result = defaultdict(list)
    fixed = Scores.create(label_scores("lac", p), gold, p.mask)
    for rep, draw in enumerate(draws):
        rng = np.random.default_rng([SEED, rep, 1])
        aps = Scores.create(label_scores("aps", p, rng), gold, p.mask)
        for name, scores in [("lac", fixed), ("aps", aps)]:
            for rule, codes in groups.items():
                result[f"{name}/{rule}"].append(scores.evaluate(draw, codes, 0.1))
            if sensitivity:
                for alpha in [0.05, 0.2]:
                    result[f"{name}/pool/{alpha}"].append(
                        scores.evaluate(draw, groups["pool"], alpha)
                    )
        if sensitivity:
            for n in [300, 600]:
                result[f"lac/joint/{n}"].append(
                    fixed.evaluate(draw.subset(n), groups["joint"], 0.1)
                )
    return {key: summarize(series) for key, series in result.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for dataset in ("clinc150", "banking77"):
        rows = load_lists(dataset)
        proxy, control = controls(dataset, rows)
        groups = grouping_codes(proxy)
        nonfit = [r for r in rows if r["split"] != "fit"]
        gold = np.array([r["gold_idx"] for r in nonfit])
        n_cal = sum(r["split"] == "cal" for r in rows) // 6
        draws = [Draw.sample(len(gold) // 6, n_cal, rep) for rep in range(REPS)]
        control.update(seed=SEED, reps=REPS, n_cal=n_cal, n_test=len(draws[0].test))
        control["joint_counts"] = stats(
            np.array([np.bincount(d.calibration % 6, minlength=6) for d in draws])
        )
        (OUT / f"{dataset}.json").write_text(json.dumps(control, indent=2) + "\n")
        for model in [*MODELS, "laya-421m", "karpo-31b"]:
            print(dataset, model, flush=True)
            z, run = load_model(dataset, model, rows)
            p = Probs.from_logits(z)
            acc = np.mean((p.p.argmax(axis=1) == gold).reshape(-1, 6), axis=0)
            res = experiment(p, gold, draws, groups, model in MODELS)
            if model == "kev-27b":
                scaled = Probs.from_logits(z, run["temperature_shipped"])
                extra = experiment(scaled, gold, draws, {"pool": groups["pool"]}, False)
                res.update({f"scaled/{k}": v for k, v in extra.items()})
            obj = {"run": run, "accuracy": acc.tolist(), "results": res}
            (OUT / f"{dataset}-{model}.json").write_text(
                json.dumps(obj, indent=1, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
