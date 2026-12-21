"""Audit a frozen FewRel panel, or analyze complete offline predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from cdm.analysis.fewrel import (
    MODELS,
    PRIMARY_MODELS,
    QUOTAS,
    REPLICATES,
    SEED,
    TASK,
    FewRelPanel,
    file_hash,
    load_scored,
    primary_result,
    request_digest,
)
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "results/logits/_prep/fewrel-v1"
GUARDS = ROOT / "configs/data/fewrel_tokens.json"


def inputs():
    source = ROOT / f"artifacts/lists/{TASK}.jsonl.gz"
    labels_path = ROOT / f"artifacts/lists/{TASK}_labels.json"
    cfg = yaml.safe_load((ROOT / f"configs/data/{TASK}.yaml").read_text())
    manifest = json.loads((ROOT / f"artifacts/lists/{TASK}_report.json").read_text())
    hashes = {
        "sha256": file_hash(source),
        "labels_sha256": file_hash(labels_path),
        "roles_sha256": file_hash(PREP / "source/roles.jsonl"),
        "config_sha256": file_hash(ROOT / f"configs/data/{TASK}.yaml"),
    }
    if (
        any(manifest.get(k) != v for k, v in hashes.items())
        or cfg != manifest["config"]
        or cfg["seed"] != SEED
        or cfg["dataset"] != TASK
        or cfg["per_relation"] != {"index": 100, **QUOTAS}
        or not manifest["gold_blind_check"]
    ):
        raise ValueError("Frozen FewRel manifest or configuration mismatch")
    rows = list(read_rows(source))
    labels = json.loads(labels_path.read_text())
    roles = {
        r["base_id"]: r for r in read_rows(PREP / "source/roles.jsonl") if r["split"] != "index"
    }
    if (
        len(roles) != 6400
        or len({r["cluster"] for r in roles.values()}) != len(roles)
        or {r["base_id"] for r in rows} != set(roles)
        or len(rows) != manifest["n_rows"]
        or any(any(r[k] != roles[r["base_id"]][k] for k in ("text", "split", "gold")) for r in rows)
    ):
        raise ValueError("FewRel source roles, duplicate clusters or inputs changed")
    hashes["lists_sha256"] = hashes.pop("sha256")
    hashes["input_sha256"] = request_digest(rows, labels, cfg["instruction"])
    guard = json.loads(GUARDS.read_text())
    if (
        guard["rows"] != len(rows)
        or guard["chunk_size"] != 1024
        or set(guard["models"]) != set(MODELS)
    ):
        raise ValueError("Unexpected FewRel token manifest")
    if guard["input_sha256"] != hashes["input_sha256"]:
        print(
            "Local retrieval data differ from the reference. Check for floating-point drift. "
            "All prompt token hashes must still match the reference."
        )
    return rows, set(labels["ids"]), hashes


def save(path, data):
    body = (json.dumps(data, sort_keys=True, allow_nan=False, indent=1) + "\n").encode()
    if path.exists():
        if path.read_bytes() != body:
            raise FileExistsError(f"refusing to overwrite {path}")
    else:
        with path.open("xb") as stream:
            stream.write(body)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=PRIMARY_MODELS)
    parser.add_argument("--logit-dir", type=Path, default=ROOT / "results/logits")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--n-boot", type=int, default=REPLICATES)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or args.n_boot < 1:
        parser.error("provide each model once and a positive bootstrap count")
    if args.n_boot != REPLICATES and args.out_dir.resolve() == ROOT / "results/fewrel/v1":
        parser.error("use a separate --out-dir for shortened bootstrap runs")
    rows, catalog, hashes = inputs()
    design = FewRelPanel.create(rows, catalog).design()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    if args.check_inputs:
        save(args.out_dir / "design.json", {**hashes, "design": design})
        return
    guard = json.loads(GUARDS.read_text())
    for model in args.models:
        run = args.logit_dir / model / TASK
        cfg = yaml.safe_load((ROOT / f"configs/models/{model}.yaml").read_text())
        if cfg["name"] != model:
            raise ValueError("model configuration mismatch")
        scored = load_scored(rows, run, cfg, hashes["input_sha256"], guard)
        panel = FewRelPanel.create(scored, catalog)
        if panel.design() != design:
            raise ValueError("scored design differs from the original panel")
        result = panel.analyze(args.n_boot)
        primary = primary_result(model, result["K20"])
        save(
            args.out_dir / f"{model}.json",
            {
                "model": model,
                **hashes,
                "manifest_sha256": file_hash(run / "run.json"),
                "verified_sha256": file_hash(run / "verified.json"),
                "guards_sha256": file_hash(GUARDS),
                "primary": primary,
                **result,
            },
        )
        print(model, primary, flush=True)


if __name__ == "__main__":
    main()
