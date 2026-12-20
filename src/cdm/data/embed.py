"""Label embeddings for confusable distractors, computed once and cached as files."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def load_cached(cache: Path, labels: Sequence[str], model: str) -> np.ndarray | None:
    meta_path = cache.with_suffix(".json")
    if not (cache.exists() and meta_path.exists()):
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("labels") != list(labels) or meta.get("model") != model:
        return None
    return np.load(cache)


def label_embeddings(
    labels: Sequence[str],
    model: str,
    cache: str | Path,
    device: str = "cpu",
    revision: str | None = None,
) -> np.ndarray:
    """Return (L, d) embeddings; load from ``cache`` (.npy + .json) when labels match."""
    cache = Path(cache)
    cached = load_cached(cache, labels, model)
    if cached is not None and (
        not revision or json.loads(cache.with_suffix(".json").read_text())["revision"] == revision
    ):
        return cached
    from huggingface_hub import model_info
    from sentence_transformers import SentenceTransformer

    revision = revision or model_info(model).sha
    encoder = SentenceTransformer(model, device=device, revision=revision)
    emb = encoder.encode(list(labels), batch_size=32, normalize_embeddings=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, emb.astype(np.float32))
    meta = {"model": model, "revision": revision, "labels": list(labels)}
    cache.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return emb


def reference_embeddings(
    labels: Sequence[str], spec: dict, cache: Path, source: Path
) -> np.ndarray:
    """Load a frozen class index only if its labels and bytes match the configuration."""
    names = json.dumps(list(labels), ensure_ascii=False).encode()
    if hashlib.sha256(names).hexdigest() != spec["names_sha256"]:
        raise ValueError("Class order differs from the frozen embedding index")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError("Unexpected embedding index digest")
    matrix = np.load(source, allow_pickle=False)
    if matrix.shape != (len(labels), 1024) or matrix.dtype != np.float32:
        raise ValueError("Expected 1,024 float32 coordinates per class")
    if cache.exists() and cache.read_bytes() != raw:
        raise ValueError("Incompatible label cache. Use a fresh output directory.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(raw)
    metadata = dict(model=spec["model"], revision=spec["revision"], labels=list(labels))
    cache.with_suffix(".json").write_text(json.dumps(metadata, indent=1))
    return matrix
