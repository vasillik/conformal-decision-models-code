"""Audit selective risk from archived retrieval_v1 logits. CPU only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cdm.analysis.retrieval import load_scored
from cdm.analysis.risk import (
    ALPHA,
    CELLS,
    CORPORA,
    CUTOFF,
    DELTA,
    FAMILY_SIZE,
    GRID,
    MODELS,
    SEED,
    TARGETS,
    evaluate,
)
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--logit-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("provide each model only once")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    source = ROOT / "artifacts/lists/retrieval_v1.jsonl.gz"
    rows = list(read_rows(source))
    protocol = {
        "dataset": "retrieval_v1",
        "lists_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "mixture": CELLS,
        "seed": SEED,
        "temperature": 1,
        "set_alpha": ALPHA,
        "risk_targets": TARGETS,
        "max_p_grid": GRID,
        "family_models": MODELS,
        "family_datasets": CORPORA,
        "family_delta": DELTA,
        "family_size": FAMILY_SIZE,
        "bonferroni_cutoff": CUTOFF,
    }
    for model in args.models:
        run = args.logit_dir / f"{model}" / "retrieval_v1"
        scored = load_scored(rows, run, model)
        report = {
            "protocol": protocol,
            "model": model,
            "manifest_sha256": hashlib.sha256((run / "run.json").read_bytes()).hexdigest(),
            "datasets": {ds: evaluate(scored, ds) for ds in CORPORA},
        }
        target = args.out_dir / f"risk-{model}.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(target)
        print(target)


if __name__ == "__main__":
    main()
