"""Build the nested candidate lists for one dataset config.

    uv run python experiments/build_lists.py configs/data/clinc150.yaml

Writes to artifacts/lists/:
  <dataset>.jsonl.gz          one row per (base item, K, composition), with its split
  <dataset>_labels.json       label space: ids, texts shown to models, domains
  <dataset>_report.json       acceptance statistics (chi-square, similarity, same-domain)
  <dataset>_sample_review.md  five example requests for inspection
Label embeddings are cached in artifacts/embeddings/.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from cdm.conformal.splits import assert_disjoint, membership, split_base_ids
from cdm.data.banking import load_banking77
from cdm.data.clinc import load_clinc150
from cdm.data.embed import label_embeddings, reference_embeddings
from cdm.data.lists import LabelSpace, build_variants, cosine_similarity, validate_lists

LOADERS = {"clinc150": load_clinc150, "banking77": load_banking77}
ROOT = Path(__file__).resolve().parents[1]


def sample_review(rows: list[dict], space: LabelSpace, n_base: int, seed: int) -> str:
    """Markdown with every variant (K x composition) of ``n_base`` random base items."""
    label = dict(zip(space.ids, space.labels, strict=True))
    domain = dict(zip(space.ids, space.domains or [""] * len(space), strict=True))
    by_base: dict[str, list[dict]] = {}
    for r in rows:
        by_base.setdefault(r["base_id"], []).append(r)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(sorted(by_base), size=n_base, replace=False)
    out = [
        "# Sample lists for review\n",
        f"{n_base} base items x {len(by_base[chosen[0]])} variants. "
        "**Bold** = gold; (domain) shown when it differs from the gold's.\n",
    ]
    for b in chosen:
        first = by_base[b][0]
        out.append(f"\n## {b} ({first['split']})\n\n> {first['text']}\n")
        out.append(f"Gold: **{label[first['gold']]}** ({domain[first['gold']]})\n")
        for r in by_base[b]:
            gd = domain[r["gold"]]
            opts = []
            for o in r["options"]:
                text = label[o] + ("" if domain[o] == gd else f" ({domain[o]})")
                opts.append(f"**{text}**" if o == r["gold"] else text)
            out.append(f"- K={r['K']}, {r['composition']}: " + " · ".join(opts))
    return "\n".join(out) + "\n"


def write_lists(path: Path, rows: list[dict]) -> None:
    """A repeated build must preserve the digest pinned by the full-catalog panel."""
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    if path.exists():
        # Older archives contain timestamps. Preserve identical panels on disk.
        if gzip.decompress(path.read_bytes()) != payload:
            raise ValueError(f"{path}: controlled lists changed, use a fresh workspace")
        return
    path.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "lists")
    args = p.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    name = cfg["dataset"]

    items, space = LOADERS[name](cfg)
    emb_cache = ROOT / "artifacts" / "embeddings" / f"{name}_labels.npy"
    spec = cfg["embedding"]
    if spec.get("reference"):
        emb = reference_embeddings(
            space.labels, spec, emb_cache, args.config.parent / spec["reference"]
        )
    else:
        emb = label_embeddings(
            space.labels, spec["model"], emb_cache, device=spec["device"], revision=spec["revision"]
        )
    sim = cosine_similarity(np.asarray(emb, dtype=np.float64))

    rows = build_variants(
        items.base_ids,
        items.texts,
        items.gold,
        space,
        sim,
        cfg["ks"],
        cfg["seed"],
        cfg["compositions"],
    )
    splits = split_base_ids(items.base_ids, cfg["splits"], seed=cfg["seed"] + 1)
    assert_disjoint(splits)
    split_col = membership([r["base_id"] for r in rows], splits)
    for r, s in zip(rows, split_col, strict=True):
        r["split"] = s
    report = validate_lists(rows, space, sim)
    report["n_rows"] = len(rows)
    report["n_base"] = {k: int(len(v)) for k, v in splits.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lists_path = args.out_dir / f"{name}.jsonl.gz"
    write_lists(lists_path, rows)
    report["sha256"] = hashlib.sha256(lists_path.read_bytes()).hexdigest()
    (args.out_dir / f"{name}_labels.json").write_text(
        json.dumps({"ids": space.ids, "labels": space.labels, "domains": space.domains}, indent=1)
    )
    (args.out_dir / f"{name}_report.json").write_text(json.dumps(report, indent=1))
    (args.out_dir / f"{name}_sample_review.md").write_text(
        sample_review(rows, space, n_base=5, seed=cfg["seed"] + 2)
    )
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
