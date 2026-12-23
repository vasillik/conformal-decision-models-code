"""Frozen ablation inputs, historical thresholds and option-ID-aligned predictions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from build_controls import load_controls
from cdm.conformal.calibrate import conformal_quantile
from cdm.conformal.scores import Probs
from paired_study import load_lists, load_model

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "results/logits"
MODELS = ("laya-421m",)
CORPORA = ("clinc150", "banking77")
SEED = 20261223
ASSIGNMENT = (20261219, 200, 0)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def stream(base, k):
    return sha(f"{SEED}/aps/{base}/{k}".encode())


def tie_key(key, label):
    return sha(f"{key}/tie/{label}".encode())


def aps_scores(probs, key):
    """One U per request and K, with tie-breakers keyed by label across interventions."""
    u = np.random.default_rng(int(key, 16)).random()
    previous = 0.0
    scores = {}
    for label in sorted(probs, key=lambda x: (-probs[x], tie_key(key, x))):
        scores[label] = previous + u * probs[label]
        previous += probs[label]
    return scores


@dataclass(frozen=True)
class Prediction:
    probs: dict
    top: str
    first_max: str
    tie: bool
    sets: dict
    token: str | None

    @classmethod
    def from_record(cls, row, record, thresholds):
        names = record["option_ids"]
        z = np.asarray(record["logits"], dtype=float)
        require(
            len(names) == len(set(names)) == row["K"] and set(names) == set(row["options"]),
            f"{row['item_id']}: option support",
        )
        require(
            z.shape == (row["K"],) and np.isfinite(z).all(), f"{row['item_id']}: invalid logits"
        )
        # Stable reduction order keeps fp noise from the evaluator out of permutation tests.
        by_id = dict(zip(names, z, strict=True))
        canonical = sorted(names)
        p = dict(zip(canonical, softmax([by_id[x] for x in canonical]), strict=True))
        key = stream(row["base_id"], row["K"])
        require(row.get("aps_key", key) == key, f"{row['item_id']}: unpaired APS")
        best = max(p.values())
        top = [x for x in canonical if p[x] == best]
        sets = dict(
            lac=frozenset(x for x, v in p.items() if 1 - v <= thresholds["lac"]),
            aps=frozenset(x for x, v in aps_scores(p, key).items() if v <= thresholds["aps"]),
        )
        return cls(
            p,
            min(top, key=lambda x: tie_key(key, x)),
            max(row["options"], key=p.get),
            len(top) > 1,
            sets,
            record.get("token_sha256"),
        )


def frozen_calibration(ds, model):
    """Match the original fixed-partition assignment in paired_checks.py."""
    original = load_lists(ds)
    logits, run = load_model(ds, model, original)
    rows = [
        dict(r, logits=z)
        for r, z in zip((row for row in original if row["split"] != "fit"), logits, strict=True)
    ]
    cal = [r for r in rows if r["split"] == "cal"]
    test = [r for r in rows if r["split"] == "test"]
    n = len(cal) // 6
    require(n == (1500 if ds == "clinc150" else 1200), f"{ds}: unexpected calibration budget")
    assignment = np.random.default_rng(ASSIGNMENT).integers(6, size=n)
    chosen = [cal[6 * i + j] for i, j in enumerate(assignment)]
    require(len({r["base_id"] for r in chosen}) == n, f"{ds}: duplicate calibration request")
    data = chosen + test
    p = Probs.from_logits([r["logits"] for r in data]).p
    lac = 1 - p[np.arange(len(data)), [r["gold_idx"] for r in data]]
    q = conformal_quantile(lac[:n], 0.1)
    aps = [
        aps_scores(dict(zip(r["options"], v[: r["K"]], strict=True)), stream(r["base_id"], r["K"]))[
            r["gold"]
        ]
        for r, v in zip(chosen, p[:n], strict=True)
    ]
    thresholds = {"lac": q, "aps": conformal_quantile(np.asarray(aps), 0.1)}
    coverage = (lac[n:] <= q).reshape(-1, 6).mean(0)
    gap = coverage[4] - coverage[5]
    count = coverage[0] - coverage[4]
    ref = read(ROOT / "results/paired/checks.json")[f"{ds}-{model}"]
    np.testing.assert_allclose([gap, count, gap - count], ref["fixed"]["gaps"], rtol=0, atol=1e-14)
    metadata = dict(
        n=n,
        assignment_sha256=sha("\n".join(r["item_id"] for r in chosen).encode()),
        thresholds=thresholds,
        archived_lac_gaps=ref["fixed"]["gaps"],
        shards_sha256=run["shards_sha256"],
        prompt=run["prompt"],
        revision=run["hf_revision"],
        precision=run["precision"],
    )
    return metadata, {r["item_id"]: r for r in test}


CAL_HASH = {
    "clinc150": "28f6013bcabf58a7ed2352d8f746e1494f4ead919219b50412b20df544d918c3",
    "banking77": "35710193b7cb0a225790ff70d2f9904e8ecc41502bd1387b21e79d9294ee17d1",
}


def check_assignment(ds, meta):
    require(meta["assignment_sha256"] == CAL_HASH[ds], f"{ds}: assignment drift")


def scored_panel(base, model):
    from cdm.infer.torch_runner import chunks_of, input_digest, load_logits, token_batch_digest

    rows, requests = load_controls()
    path = base / model / "ablations_v1"
    run = read(path / "run.json")
    guard = read(ROOT / "configs/data/laya_controls.json")
    require(run["model"] == model and run["dataset"] == "ablations_v1", "wrong control run")
    require(
        input_digest(chunks_of(rows, guard["chunk_size"]), requests) == guard["input_sha256"],
        "control inputs changed",
    )
    for k, v in guard.items():
        require(run[k] == v, f"{model}: changed {k}")
    files = {p.name: sha(p.read_bytes()) for p in path.glob("shard_*.parquet")}
    require(
        files == read(path / "verified.json") and len(files) == run["n_chunks"],
        "shard hash mismatch",
    )
    if (path / "skipped.jsonl").exists():
        require(not (path / "skipped.jsonl").read_text().strip(), "incomplete scoring panel")
    records = load_logits(path).to_pylist()
    require(len(records) == len(rows), "missing ablation records")
    batches = [
        token_batch_digest([r["token_sha256"] for r in c])
        for c in chunks_of(records, run["chunk_size"])
    ]
    require(batches == guard["token_batches"], "preflight tokens differ")
    by_id = {r["item_id"]: r for r in records}
    require(by_id.keys() == {r["item_id"] for r in rows}, "ID mismatch")
    for r in rows:
        rec = by_id[r["item_id"]]
        for k in ("model", "hf_revision", "prompt", "dataset", "precision", "backend"):
            require(rec[k] == run[k], f"mixed {k}")
        for k in ("base_id", "split", "composition", "K", "gold_idx"):
            require(rec[k] == r[k], f"{r['item_id']}: changed {k}")
        require(rec["option_ids"] == r["options"], f"{r['item_id']}: incorrect displayed order")
    return (
        rows,
        by_id,
        run,
        dict(
            run=sha((path / "run.json").read_bytes()),
            verified=sha((path / "verified.json").read_bytes()),
            source=run["source_sha256"],
            panel=guard["input_sha256"],
        ),
    )


def validate_probe(row, archive):
    ref = archive[row["archive_id"]]
    action = row["intervention"]
    require(
        ref["base_id"] == row["base_id"]
        and ref["gold"] == row["probe_intent"]
        and ref["gold"] in row["options"],
        "wrong original query or reference label",
    )
    if action.endswith("-mask"):
        require(
            row["gold"] is None and row["gold_idx"] is None and row["text"] == "[MASKED]",
            "masked text has no gold",
        )
    elif action.endswith("-swap"):
        donor = archive[row["donor_base_id"] + "|K20|confusable"]
        require(
            donor["text"] == row["text"] and donor["gold"] == row["gold"] != ref["gold"],
            "donor mismatch",
        )
    else:
        require(row["text"] == ref["text"] and row["gold"] == ref["gold"], "changed control query")
    if action in ("original", "nearest-mask", "nearest-swap"):
        require(row["options"] == ref["options"], "control options changed")
    if action.startswith("perm"):
        require(
            row["options"] != ref["options"] and set(row["options"]) == set(ref["options"]),
            "invalid order intervention",
        )
    idx = row["options"].index(row["gold"]) if row["gold"] in row["options"] else None
    require(row["gold_idx"] == idx, "wrong optional gold index")
    return ref
