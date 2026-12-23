"""Plan, prepare, score or analyze the paper's separate experimental panels."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml
from main import MODELS, PROMPTS, ROOT, inputs, sha256, token_checks

from cdm.infer.torch_runner import input_digest, load_logits, token_batch_digest

MODEL_NAMES = tuple(sorted(p.stem for p in MODELS.glob("*.yaml")))
INTENTS = ("clinc150", "banking77", "retrieval_v1", "massive_v1")
LAYA_ONLY = ("full_v1", "ablations_v1")
SIZES = dict(
    clinc150=27000,
    banking77=18480,
    retrieval_v1=45480,
    massive_v1=23575,
    full_v1=14010,
    fewrel_v1=23680,
    ablations_v1=6584,
)
INTENT_ANALYSES = (
    "clef_precision",
    "paired_study",
    "paired_checks",
    "analyze_shifts",
    "set_calibration",
    "retriever_shift",
    "retriever_shift_controls",
    "economics",
    "selective_baselines",
    "run_decision_audit",
    "full_catalog",
    "laya_scale",
    "laya_controls",
)


def panels(model, scope):
    if model not in MODEL_NAMES:
        raise ValueError(f"Unknown checkpoint {model}")
    if scope == "fewrel":
        return ("fewrel_v1",)
    tasks = INTENTS + (LAYA_ONLY if model == "laya-421m" else ())
    return tasks + (("fewrel_v1",) if scope == "all" else ())


def commands(action, scope, model=None):
    if action == "score":
        for task in panels(model, scope):
            yield ["main.py", "--model", model, "--dataset", task]
    elif action == "prepare":
        if scope != "fewrel":
            yield ["experiments/prepare_data.py"]
            for name in ("massive", "retrieval"):
                yield [
                    f"experiments/analyze_{name}.py",
                    "--check-inputs",
                    "--out-dir",
                    "results/design",
                ]
        if scope != "intent":
            yield ["experiments/prepare_data.py", "--fewrel-only"]
            yield ["-m", "experiments.build_fewrel"]
            yield [
                "-m",
                "experiments.analyze_fewrel",
                "--check-inputs",
                "--out-dir",
                "results/fewrel/v1",
            ]
    elif action == "analyze":
        if scope != "fewrel":
            for name in ("massive", "retrieval"):
                yield [
                    f"experiments/analyze_{name}.py",
                    "--models",
                    *MODEL_NAMES,
                    "--logit-dir",
                    "results/logits",
                    "--out-dir",
                    f"results/{name}",
                ]
            for name in INTENT_ANALYSES:
                yield [f"experiments/{name}.py"]
            for name in ("risk", "massive_risk"):
                yield [
                    f"experiments/analyze_{name}.py",
                    "--logit-dir",
                    "results/logits",
                    "--out-dir",
                    "results/risk",
                ]
            yield ["experiments/paper_checks.py", "--out", "results/replication/paper.json"]
        if scope != "intent":
            yield [
                "-m",
                "experiments.analyze_fewrel",
                "--out-dir",
                "results/fewrel/v1",
                "--models",
                *MODEL_NAMES,
            ]
            yield ["-m", "experiments.fewrel_quota"]
        options = [] if scope == "all" else [f"--{scope}-only"]
        yield ["make_tables.py", "--from-run", "results", *options]


def verify_scores(folder: Path, model: str, task: str, rows, digest: str):
    """Check provenance, inventory and alignment, including historical controlled lists."""
    run = json.loads((folder / "run.json").read_text())
    config = yaml.safe_load((MODELS / f"{model}.yaml").read_text())
    prompt = "laya-en-choice-h512-v1" if task == "full_v1" else PROMPTS[config["family"]]
    expected = dict(
        model=model,
        hf_revision=config["revision"],
        hf_id=config["hub_id"],
        prompt=prompt,
        n_rows=len(rows),
    )
    if run.get("synthetic") or any(run.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{folder}: wrong checkpoint, prompt or list count")
    if task not in ("clinc150", "banking77") or "input_sha256" in run:
        if run.get("dataset") != task or run.get("input_sha256") != digest:
            raise ValueError(f"{folder}: score inputs differ from prepared data")
    manifest = json.loads((folder / "verified.json").read_text())
    actual = {p.name: sha256(p) for p in folder.glob("shard_*.parquet")}
    if not actual or manifest != actual or len(actual) != run["n_chunks"]:
        raise ValueError(f"{folder}: incomplete or modified shards")
    scores = load_logits(folder)
    reference = token_checks(model, task)
    if reference is not None:
        tokens = scores["token_sha256"].to_pylist()
        size = run["chunk_size"]
        batches = tuple(
            token_batch_digest(tokens[i : i + size]) for i in range(0, len(tokens), size)
        )
        if batches != reference:
            raise ValueError(f"{folder}: input token hashes differ from the study")
    for name, value in (("model", model), ("hf_revision", config["revision"]), ("dataset", task)):
        if scores[name].unique().to_pylist() != [value]:
            raise ValueError(f"{folder}: mixed {name}")
    for name, field in (
        ("item_id", "item_id"),
        ("option_ids", "options"),
        ("gold_idx", "gold_idx"),
        ("split", "split"),
        ("K", "K"),
    ):
        if scores[name].to_pylist() != [row[field] for row in rows]:
            raise ValueError(f"{folder}: {field} differs from prepared data")


def verify(scope):
    folders = {
        (m, t): ROOT / "results/logits" / m / t for m in MODEL_NAMES for t in panels(m, scope)
    }
    missing = [f"{m}/{t}" for (m, t), d in folders.items() if not (d / "verified.json").is_file()]
    if missing:
        raise FileNotFoundError("Run scoring for the missing panels: " + ", ".join(missing))
    for task in dict.fromkeys(t for _, t in folders):
        rows, requests = inputs(task)
        if len(rows) != SIZES[task]:
            raise ValueError(f"{task}: unexpected list count")
        rows.sort(key=lambda r: r["item_id"])
        digest = input_digest([rows], requests)
        for (model, t), directory in folders.items():
            if t == task:
                verify_scores(directory, model, task, rows, digest)
                print("Verified", model, task, len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare", "score", "verify", "analyze"))
    parser.add_argument("--scope", choices=("all", "intent", "fewrel"), default="all")
    parser.add_argument("--model", choices=MODEL_NAMES, help="One checkpoint to score")
    args = parser.parse_args()
    if (args.action == "score") != bool(args.model):
        parser.error("Use --model exactly when scoring")
    if args.action == "plan":
        for m in MODEL_NAMES:
            tasks = panels(m, args.scope)
            count = sum(SIZES[t] for t in tasks)
            print(f"{m:16} {count:>8,} lists   {', '.join(tasks)}")
    if args.action in ("verify", "analyze"):
        verify(args.scope)
    for cmd in commands(args.action, args.scope, args.model):
        print("Running", *cmd, flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
