"""Resumable scoring of a whole list set by one model under PyTorch (a rented GPU).

The rows are put in a fixed order (sorted by item id) and cut into chunks of ``chunk_size``;
chunk ``c`` always holds the same rows. Numerical results can still depend on the GPU,
kernels and batch shapes. Each chunk is one pass of ``adapter.score(...)``, which returns the
raw logits over the offered options directly, and is written as ``shard_<c>.parquet``
(temporary file, then rename). A restart skips the chunks already on disk, so a crash or a
reboot loses at most the chunk in progress.

Each row follows the logit record schema: raw logits over the offered options (in list
order), the list's metadata and the provenance of the run.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema(
    [
        ("item_id", pa.string()),
        ("base_id", pa.string()),
        ("dataset", pa.string()),
        ("split", pa.string()),
        ("K", pa.int32()),
        ("composition", pa.string()),
        ("option_ids", pa.list_(pa.string())),
        ("gold_idx", pa.int32()),
        ("logits", pa.list_(pa.float32())),
        ("release_logits", pa.list_(pa.float32())),
        ("n_tokens", pa.int32()),
        ("token_sha256", pa.string()),
        ("chunk", pa.int32()),
        ("model", pa.string()),
        ("family", pa.string()),
        ("hf_id", pa.string()),
        ("hf_revision", pa.string()),
        ("temperature_shipped", pa.float64()),
        ("precision", pa.string()),
        ("backend", pa.string()),
        ("backend_version", pa.string()),
        ("code_commit", pa.string()),
        ("prompt", pa.string()),
        ("token_budget", pa.int32()),
        ("chunk_size", pa.int32()),
        ("timestamp", pa.string()),
    ]
)


@dataclass(frozen=True)
class RunConfig:
    model: dict  # the model config (configs/models/*.yaml)
    dataset: str
    chunk_size: int = 512
    token_budget: int = 4096
    out_dir: Path = Path("results/logits")
    max_k: int | None = None  # lists with more options are skipped (None = no limit)
    token_batches: tuple[str, ...] | None = None  # frozen preflight digests, in chunk order


def code_commit(repo: Path) -> str:
    if (repo / ".cdm-commit").is_file() and not (repo / ".git").exists():
        return (repo / ".cdm-commit").read_text().strip()
    try:
        rev = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def chunks_of(rows: list[dict], size: int) -> list[list[dict]]:
    ordered = sorted(rows, key=lambda r: r["item_id"])
    return [ordered[i : i + size] for i in range(0, len(ordered), size)]


def shard_path(out: Path, c: int) -> Path:
    return out / f"shard_{c:05d}.parquet"


def done_chunks(out: Path) -> set[int]:
    return {int(p.stem.split("_")[1]) for p in out.glob("shard_*.parquet")}


def source_digest(repo: Path) -> str:
    """Distinguish different working copies of the same (possibly dirty) commit."""
    digest = hashlib.sha256()
    if (repo / "main.py").exists():
        digest.update((repo / "main.py").read_bytes())
    for folder in ("src", "experiments"):
        for path in sorted((repo / folder).rglob("*.py")):
            digest.update(path.relative_to(repo).as_posix().encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def input_digest(chunks: list[list[dict]], requests: dict) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        for row in chunk:
            digest.update(json.dumps(row, sort_keys=True).encode())
            digest.update(requests[row["item_id"]].to_json().encode())
    return digest.hexdigest()


def shard_id(run: dict, chunk: int) -> bytes:
    return hashlib.sha256(json.dumps([run, chunk], sort_keys=True).encode()).hexdigest().encode()


def check_shards(out: Path, run: dict) -> set[int]:
    """Reject legacy or mixed runs, including shards copied under a different name."""
    done = done_chunks(out)
    if done and (
        not (out / "run.json").is_file() or json.loads((out / "run.json").read_text()) != run
    ):
        raise ValueError(f"{out}: incompatible run manifest, use a separate output directory")
    for c in sorted(done):
        meta = pq.read_metadata(shard_path(out, c)).metadata or {}
        if c not in range(run["n_chunks"]) or meta.get(b"cdm_id") != shard_id(run, c):
            raise ValueError(f"{out}: incompatible shard {c}, use a separate output directory")
    return done


def write_shard(path: Path, records: list[dict], identity: bytes, skipped: list[dict]) -> None:
    # Store skips with the committed chunk. A failed chunk leaves neither scores nor skips.
    tmp = path.with_name(path.name + ".partial")
    schema = SCHEMA.with_metadata({b"cdm_id": identity, b"skipped": json.dumps(skipped).encode()})
    pq.write_table(pa.Table.from_pylist(records, schema=schema), tmp)
    tmp.rename(path)


def export_skips(out: Path) -> int:
    """Rebuild the JSONL projection, including previously finished chunks on resume."""
    skipped = [
        row
        for c in sorted(done_chunks(out))
        for row in json.loads(pq.read_metadata(shard_path(out, c)).metadata[b"skipped"])
    ]
    path = out / "skipped.jsonl"
    if skipped or path.exists():
        tmp = path.with_suffix(".partial")
        tmp.write_text("".join(json.dumps(s) + "\n" for s in skipped))
        tmp.replace(path)
    return len(skipped)


def token_batch_digest(hashes: list[str]) -> str:
    return hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()


def score_chunks_torch(
    cfg: RunConfig,
    rows: list[dict],
    requests: dict,  # item_id -> DecisionRequest
    adapter,
    provenance: dict,
    log: Callable[..., None] | None = None,
) -> dict:
    """Score every chunk not on disk yet. Returns a summary."""
    out = cfg.out_dir / cfg.model["name"] / cfg.dataset
    out.mkdir(parents=True, exist_ok=True)
    chunks = chunks_of(rows, cfg.chunk_size)
    run = {
        **provenance,
        "dataset": cfg.dataset,
        "model_config": cfg.model,
        "source_sha256": source_digest(Path(__file__).resolve().parents[3]),
        "input_sha256": input_digest(chunks, requests),
        "n_rows": len(rows),
        "n_chunks": len(chunks),
        "chunk_size": cfg.chunk_size,
        "token_budget": cfg.token_budget,
        "max_k": cfg.max_k,
        "token_batches": list(cfg.token_batches) if cfg.token_batches is not None else None,
    }
    if cfg.token_batches is not None and len(cfg.token_batches) != len(chunks):
        raise ValueError("preflight and inference chunk counts differ")
    done = check_shards(out, run)
    if not done:
        (out / "run.json").write_text(json.dumps(run, indent=1))
    todo = [c for c in range(len(chunks)) if c not in done]
    t_start, n_done = time.time(), 0
    for k, c in enumerate(todo):
        chunk = chunks[c]
        kept_rows, kept_reqs, enc, skipped = [], [], [], []
        for r in chunk:
            if cfg.max_k is not None and r["K"] > cfg.max_k:  # outside this run's K range
                skipped.append(
                    {
                        "item_id": r["item_id"],
                        "reason": f"ValueError: K={r['K']} is above the run's limit of {cfg.max_k}",
                    }
                )
                continue
            q = requests[r["item_id"]]
            if cfg.dataset in ("retrieval_v1", "massive_v1", "fewrel_v1"):
                # Keep the gold label solely for the evaluator. Never pass it to the scorer.
                options = r["options"]
                idx = options.index(r["gold"]) if r["gold"] in options else None
                if idx != r["gold_idx"] or (idx is not None) != r["gold_in_list"]:
                    raise ValueError(f"{q.item_id}: inconsistent retrieved gold")
            q = replace(q, gold_idx=None)
            try:
                enc.append(adapter.encode(q))
            except (ValueError, KeyError) as e:  # this model cannot take the list
                if cfg.dataset in ("retrieval_v1", "massive_v1", "fewrel_v1"):
                    raise RuntimeError(f"unscorable preflighted item {q.item_id}") from e
                reason = f"{type(e).__name__}: {e}"[:200]
                skipped.append({"item_id": r["item_id"], "reason": reason})
                continue
            kept_rows.append(r)
            kept_reqs.append(q)
        token_hashes = [
            hashlib.sha256(np.asarray(e.ids, dtype="<u4").tobytes()).hexdigest() for e in enc
        ]
        if (
            cfg.token_batches is not None
            and token_batch_digest(token_hashes) != cfg.token_batches[c]
        ):
            raise ValueError(f"prompt tokens differ from local preflight in chunk {c}")
        t0 = time.time()
        zs = adapter.score(enc, kept_reqs, cfg.token_budget) if enc else []
        seconds = time.time() - t0
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        records = []
        secondary = getattr(adapter, "release_logits", None) if enc else None
        if secondary is None:
            secondary = [None] * len(zs)
        for r, e, z, token_hash, alt in zip(
            kept_rows, enc, zs, token_hashes, secondary, strict=True
        ):
            if alt is not None and (len(alt) != r["K"] or not np.isfinite(alt).all()):
                raise ValueError(f"invalid secondary logits for {r['item_id']}")
            z = np.asarray(z, dtype=np.float32)
            if z.shape != (r["K"],) or not np.isfinite(z).all():
                raise ValueError(f"invalid logits for {r['item_id']}")
            records.append(
                {
                    "item_id": r["item_id"],
                    "base_id": r["base_id"],
                    "dataset": cfg.dataset,
                    "split": r["split"],
                    "K": r["K"],
                    "composition": r["composition"],
                    "option_ids": r["options"],
                    "gold_idx": r["gold_idx"],
                    "logits": z.tolist(),
                    "release_logits": None if alt is None else alt.tolist(),
                    "n_tokens": len(e.ids),
                    "token_sha256": token_hash,
                    "chunk": c,
                    **provenance,
                    "timestamp": stamp,
                    "token_budget": cfg.token_budget,
                    "chunk_size": cfg.chunk_size,
                }
            )
        write_shard(shard_path(out, c), records, shard_id(run, c), skipped)
        n_done += len(records)
        rate = n_done / (time.time() - t_start)
        remaining = sum(len(chunks[x]) for x in todo[k + 1 :])
        acc = (
            float(np.mean([int(np.argmax(x["logits"])) == x["gold_idx"] for x in records]))
            if records
            else None
        )
        if log:
            log(
                "chunk",
                chunk=c,
                rows=len(records),
                skipped=len(skipped),
                seconds=round(seconds, 1),
                items_per_s=round(rate, 3),
                tokens_per_s=round(sum(x["n_tokens"] for x in records) / max(seconds, 1e-9), 1),
                eta_hours=round(remaining / max(rate, 1e-9) / 3600, 2),
                accuracy=round(acc, 3) if acc is not None else None,
            )
    return {
        "chunks": len(chunks),
        "scored_now": len(todo),
        "rows": len(rows),
        "skipped": export_skips(out),
        "out": str(out),
    }


def load_logits(out: Path) -> pa.Table:
    """Load complete new runs and allow read-only access to historical shards."""
    manifest = Path(out) / "run.json"
    if manifest.is_file():
        run = json.loads(manifest.read_text())
        if "input_sha256" in run and len(check_shards(out, run)) != run["n_chunks"]:
            raise ValueError(f"{out}: incomplete run")
    tables = [
        pq.read_table(p).replace_schema_metadata()
        for p in sorted(Path(out).glob("shard_*.parquet"))
    ]
    if not tables:
        raise FileNotFoundError(f"no shards in {out}")
    return pa.concat_tables(tables).sort_by("item_id")
