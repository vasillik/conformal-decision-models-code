"""Frozen diagnostics for one adapter. No cloud calls or weight downloads."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax

from cdm.conformal.calibrate import conformal_quantile

ROOT = Path(__file__).resolve().parents[3]
LARGE = ("clef", "glide-27b", "kev-27b", "qwen3.8-27b")
CELLS = [(k, mode) for k in (5, 10, 20) for mode in ("random", "confusable")]
SELECTION = {"short": 3, "long": 3, "lac": 3, "aps": 3, "hash": 4}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def signature(enc) -> str:
    return digest(np.asarray(enc.ids, dtype="<u4").tobytes())


def datasets(name):
    if name in LARGE:
        return ("clinc150", "banking77")
    raise ValueError(f"unregistered parity model: {name}")


def uniforms(item_id, k):
    seed = int(digest(("parity-v1/" + item_id).encode())[:16], 16)
    return np.random.default_rng(seed).random(k + 1)


def scores(row, p):
    """Reuse the same APS boundary draw and tie keys across all implementations."""
    keys = uniforms(row["item_id"], row["K"])
    order = np.lexsort((keys[1:], -p))
    ranked = p[order]
    aps = np.empty_like(p)
    aps[order] = np.cumsum(ranked) - ranked + keys[0] * ranked
    return np.array([1 - p, aps])


def sample(rows):
    """LAC and APS cutoffs from a single assigned list per original calibration item."""
    cal = []
    cells = {g: [] for g in CELLS}
    for r in rows:
        cell = (r["K"], r["composition"])
        if r["split"] == "cal":
            assignment = int(digest(r["base_id"].encode()), 16) % 6
            if CELLS[assignment] == cell:
                cal.append(scores(r, softmax(r["logits"]))[:, r["gold_idx"]])
        elif r["split"] == "test":
            cells[cell].append(r)
    q = np.array([conformal_quantile(s, 0.1) for s in np.array(cal).T])
    selected, used = [], set()
    for pool in cells.values():
        for r in pool:
            s = scores(r, softmax(r["logits"]))
            distance = np.min(abs(s - q[:, None]), axis=1)
            r["order"] = dict(
                short=r["n_tokens"],
                long=-r["n_tokens"],
                lac=distance[0],
                aps=distance[1],
                hash=digest(r["item_id"].encode()),
            )
        for reason, n in SELECTION.items():
            ordered = sorted(
                (r for r in pool if r["base_id"] not in used),
                key=lambda r: (r["order"][reason], r["item_id"]),
            )
            for r in ordered[:n]:
                used.add(r["base_id"])
                selected.append(dict(r, reason=reason, thresholds=q.tolist()))
    return selected


def validate_pack(pack, cfg):
    name = cfg["name"]
    for field in ("name", "revision", "family", "hub_id", "base", "base_revision"):
        if pack["config"].get(field) != cfg.get(field):
            raise ValueError(f"{name}: mismatched field {field}")
    expected = {
        (ds, k, c, reason): n
        for ds in datasets(name)
        for k, c in CELLS
        for reason, n in SELECTION.items()
    }
    rows = pack["rows"]
    groups = Counter((r["dataset"], r["K"], r["composition"], r["reason"]) for r in rows)
    if expected != groups or len({r["base_id"] for r in rows}) != len(rows):
        raise ValueError(f"{name}: invalid counts or repeated request")
    for r in rows:
        k = r["K"]
        if (
            len(r["options"]) != k
            or len(set(r["options"])) != k
            or len(r["logits"]) != k
            or not np.isfinite(r["logits"]).all()
            or r["item_id"] != f"{r['base_id']}|K{k}|{r['composition']}"
            or r["split"] != "test"
            or not 0 <= r["gold_idx"] < k
            or not np.isfinite(r["thresholds"]).all()
        ):
            raise ValueError(f"invalid control {r['item_id']}")


def read_pack(cfg):
    """Select controls from local runs without exporting requests or scores."""
    import yaml

    from cdm.infer.torch_runner import load_logits
    from cdm.models.request import read_rows

    name = cfg["name"]
    pack = {"config": cfg, "rows": [], "archive_sha256": {}}
    for ds in datasets(name):
        folder = ROOT / "results/logits" / name / ds
        run = json.loads((folder / "run.json").read_text())
        shards = {p.name: digest(p.read_bytes()) for p in sorted(folder.glob("shard_*.parquet"))}
        if (
            not shards
            or shards != json.loads((folder / "verified.json").read_text())
            or run["hf_revision"] != cfg["revision"]
            or run["model"] != name
        ):
            raise ValueError(f"{ds}/{name}: invalid checkpoint or changed shards")
        pack["archive_sha256"][ds] = digest(json.dumps(shards, sort_keys=True).encode())
        if pack.setdefault("temperature", run["temperature_shipped"]) != run["temperature_shipped"]:
            raise ValueError("Temperature changed between datasets")
        panel = sample(load_logits(folder).to_pylist())
        by_id = {r["item_id"]: r for r in panel}
        lists = ROOT / "artifacts/lists"
        labels = json.loads((lists / f"{ds}_labels.json").read_text())
        text = dict(zip(labels["ids"], labels["labels"], strict=True))
        instruction = yaml.safe_load((ROOT / f"configs/data/{ds}.yaml").read_text())["instruction"]
        for r in read_rows(lists / f"{ds}.jsonl.gz"):
            x = by_id.get(r["item_id"])
            if x is None:
                continue
            if (
                r["options"] != x["option_ids"]
                or x["gold_idx"] != r["gold_idx"]
                or x["dataset"] != ds
            ):
                raise ValueError(f"option mismatch for {r['item_id']}")
            x.pop("order")
            x.update(
                options=[text[k] for k in r["options"]],
                state=r["text"],
                instruction=instruction,
                token_signature=x.get("token_sha256"),
            )
        pack["rows"].extend(panel)
    validate_pack(pack, cfg)
    return pack


def probabilities(rows, logits, temperature=1.0):
    probs = []
    for r, z in zip(rows, logits, strict=True):
        z = np.asarray(z, dtype=float)
        if z.shape != (r["K"],) or not np.isfinite(z).all() or temperature <= 0:
            raise ValueError(f"invalid logits: {r['item_id']}")
        probs.append(softmax(z / temperature))
    return probs


def limits(reference_repeat):
    """Fixed floor plus bounded allowance for variability across reference batch shapes."""
    return {
        "max_dp": min(0.20, max(0.10, 2 * reference_repeat["max_dp"])),
        "mean_tv": min(0.012, max(0.005, 3 * reference_repeat["mean_tv"])),
        "p99_dp": min(0.10, max(0.05, 2 * reference_repeat["p99_dp"])),
        "max_rank_margin": 0.10,
    }


def compare(rows, expected, actual):
    """Compare probability vectors in input order at fixed archived thresholds."""
    worst, tv, ranks, changes = [], [], [], []
    for r, p, a in zip(rows, expected, actual, strict=True):
        p, a = np.asarray(p, dtype=float), np.asarray(a, dtype=float)
        for vector in (p, a):
            if (
                vector.shape != (r["K"],)
                or not np.isfinite(vector).all()
                or abs(vector.sum() - 1) > 1e-6
                or (vector < 0).any()
            ):
                raise ValueError(f"invalid probabilities for {r['item_id']}")
        d = np.abs(p - a)
        worst.append(float(d.max()))
        tv.append(float(d.sum() / 2))
        i, j = int(p.argmax()), int(a.argmax())
        if i != j:
            ranks.append(float(max(p[i] - p[j], a[j] - a[i])))
        q = np.array(r["thresholds"])[:, None]
        expected_set, actual_set = scores(r, p) <= q, scores(r, a) <= q
        if i != j or np.any(expected_set != actual_set):
            changes.append(
                {
                    "item_id": r["item_id"],
                    "selection": r["reason"],
                    "gold_idx": r["gold_idx"],
                    "argmax": [i, j],
                    "max_dp": worst[-1],
                    "sets": [
                        [np.flatnonzero(y).tolist() for y in x] for x in (expected_set, actual_set)
                    ],
                }
            )
    result = {
        "n": len(rows),
        "max_dp": max(worst),
        "p99_dp": float(np.quantile(worst, 0.99)),
        "mean_tv": float(np.mean(tv)),
        "max_tv": max(tv),
        "argmax_changes": len(ranks),
        "roundoff_ties": sum(margin <= 1e-7 for margin in ranks),
        "max_rank_margin": max(ranks, default=0.0),
        "worst_item": rows[int(np.argmax(worst))]["item_id"],
        "changes": changes,
    }
    for k, method in enumerate(("lac", "aps")):
        pairs = [(x["sets"][0][k], x["sets"][1][k], x["gold_idx"]) for x in changes]
        result[method] = {
            "different": sum(old != new for old, new, _ in pairs),
            "coverage_changed": sum((y in old) != (y in new) for old, new, y in pairs),
            "route_changed": sum((len(old) == 1) != (len(new) == 1) for old, new, _ in pairs),
        }
    return result


def violations(stats, bounds):
    failures = [k for k, threshold in bounds.items() if stats[k] > threshold]
    if stats["argmax_changes"] - stats["roundoff_ties"] > max(1, 0.05 * stats["n"]):
        failures.append("argmax_changes")
    # 6/16 controls deliberately straddle a LAC/APS boundary. Log every transition.
    for method in ("lac", "aps"):
        if stats[method]["different"] > max(1, 0.25 * stats["n"]):
            failures.append(method + "_set_changes")
    return failures
