"""Score candidate lists with the six fixed decision systems."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from experiments.build_catalog import load_panel

from cdm.infer.torch_runner import RunConfig, code_commit, load_logits, score_chunks_torch
from cdm.models.request import read_rows, requests_from_rows

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "configs/models"
TASKS = (
    "clinc150",
    "banking77",
    "retrieval_v1",
    "massive_v1",
    "full_v1",
    "fewrel_v1",
    "ablations_v1",
)
PROMPTS = {
    "karpo": "karpo-blocks-v1",
    "laya": "laya-en-choice-h384-v1",
    "kev": "kev-encode-v1",
    "letters": "letters-v1",
    "glide": "glide-v1",
    "clef": "clef-joint-schema-v1",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(task):
    if task == "ablations_v1":
        from experiments.build_controls import load_controls

        return load_controls()
    if task == "full_v1":
        return load_panel()
    lists = ROOT / "artifacts/lists"
    path = lists / f"{task}.jsonl.gz"
    info = json.loads((lists / f"{task}_report.json").read_text())
    if sha256(path) != info["sha256"]:
        raise ValueError(f"{task} does not match the list manifest")
    labels = json.loads((lists / f"{task}_labels.json").read_text())
    display = dict(zip(labels["ids"], labels["labels"], strict=True))
    config = yaml.safe_load((ROOT / f"configs/data/{task}.yaml").read_text())
    rows = list(read_rows(path))
    requests = {q.item_id: q for q in requests_from_rows(rows, display, config["instruction"])}
    if len(requests) != len(rows) or len(rows) != info["n_rows"]:
        raise ValueError("Incomplete panel or duplicate list IDs")
    return rows, requests


def load_adapter(cfg, device, budget):
    from huggingface_hub import snapshot_download

    from cdm.models.torch_adapters import load_torch_adapter

    if cfg["family"] in ("laya", "karpo"):
        path = snapshot_download(
            cfg["hub_id"], revision=cfg["revision"], allow_patterns=cfg["allow_patterns"]
        )
        if cfg["family"] == "karpo":
            from karpo_decision.decider import Decider

            from cdm.models.karpo import KarpoAdapter

            return KarpoAdapter(
                Decider.from_pretrained(Path(path), device=device, token_budget=budget)
            )
        cfg = dict(cfg, local_checkpoint=path)
    adapter = load_torch_adapter(cfg, device=device, token_budget=budget)
    if hasattr(adapter, "source_model"):
        del adapter.source_model
    return adapter


def token_checks(model, task):
    folder = ROOT / "configs/data"
    if task in ("retrieval_v1", "massive_v1"):
        guard = json.loads((folder / "intent_tokens.json").read_text())[task]
        return tuple(guard["models"][model])
    if task == "fewrel_v1":
        guard = json.loads((folder / "fewrel_tokens.json").read_text())
        return tuple(guard["models"][model])
    if task == "ablations_v1":
        guard = json.loads((folder / "laya_controls.json").read_text())
        return tuple(guard["token_batches"])
    return None


def run(model, task, limit):
    import torch
    import transformers

    cfg = yaml.safe_load((MODELS / f"{model}.yaml").read_text())
    rows, requests = inputs(task)
    full = task == "full_v1"
    controls = task == "ablations_v1"
    if (full or controls) and model != "laya-421m":
        raise ValueError(f"{task} is only reported for Laya")
    if limit:
        rows = sorted(rows, key=lambda row: row["item_id"])[:limit]
    device = "cpu" if cfg["family"] == "laya" else "cuda"
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected checkpoint requires a BF16-capable CUDA device.")
    if device == "cpu":
        torch.set_num_threads(5)
    budget = 8192 if cfg["family"] in ("laya", "karpo") else 32768
    if controls:
        budget = 2048
    if full:
        budget = 1536
        cfg = dict(cfg, head_max_len=512)
    adapter = load_adapter(cfg, device, budget)
    if model == "clef" and task in ("retrieval_v1", "massive_v1"):
        adapter.enable_precision_check()
    if full:
        adapter.head_max_len = cfg["head_max_len"]
    provenance = {
        "model": model,
        "family": cfg["family"],
        "hf_id": cfg["hub_id"],
        "hf_revision": cfg["revision"],
        "temperature_shipped": None
        if device == "cpu"
        else float(getattr(adapter, "temperature", 1)),
        "precision": "bf16" if device == "cuda" else "fp32",
        "backend": f"torch-{device}",
        "backend_version": f"torch {torch.__version__}, transformers {transformers.__version__}",
        "code_commit": code_commit(ROOT),
        "prompt": "laya-en-choice-h512-v1" if full else PROMPTS[cfg["family"]],
    }
    output = ROOT / ("output/smoke" if limit else "results/logits")
    token_batches = None if limit else token_checks(model, task)
    settings = RunConfig(
        cfg,
        task,
        chunk_size={"full_v1": 256, "ablations_v1": 512}.get(task, 1024),
        token_budget=budget,
        out_dir=output,
        token_batches=token_batches,
        max_k=cfg.get("max_k"),
    )
    summary = score_chunks_torch(
        settings,
        rows,
        requests,
        adapter,
        provenance,
        lambda event, **fields: print(event, fields, flush=True),
    )
    root = output / model / task
    ids = load_logits(root)["item_id"].to_pylist()
    if summary["skipped"] or len(ids) != len(rows) or set(ids) != {r["item_id"] for r in rows}:
        raise ValueError("Refusing to evaluate an incomplete panel")
    checks = {p.name: sha256(p) for p in sorted(root.glob("shard_*.parquet"))}
    manifest = root / "verified.json"
    if manifest.exists() and json.loads(manifest.read_text()) != checks:
        raise ValueError("Stored predictions changed")
    manifest.write_text(json.dumps(checks, indent=2) + "\n")
    print(f"Verified {len(rows)} lists in {root}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--model", choices=sorted(p.stem for p in MODELS.glob("*.yaml")), required=True
    )
    cli.add_argument("--dataset", choices=TASKS, required=True)
    cli.add_argument(
        "--limit", type=int, help="Score the first N lists in a separate smoke-test directory"
    )
    args = cli.parse_args()
    if args.dataset in ("full_v1", "ablations_v1") and args.model != "laya-421m":
        cli.error("The full inventory and order controls are reported only for Laya.")
    if args.limit is not None and args.limit < 1:
        cli.error("Provide a positive limit.")
    run(args.model, args.dataset, args.limit)
