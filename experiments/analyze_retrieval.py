"""Audit retrieval input or compute conditional CP and end-to-end routing metrics on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cdm.analysis.retrieval import (
    DATASETS,
    GENERATORS,
    ROOT,
    Panel,
    load_scored,
    request_digest,
    validate_rows,
)
from cdm.models.request import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logit-dir", type=Path, help="Directory containing <model> runs")
    parser.add_argument(
        "--models", nargs="+", default=["clef", "qwen3.8-27b", "kev-27b", "glide-27b"]
    )
    parser.add_argument("--generator", choices=["both", *GENERATORS], default="both")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--check-inputs", action="store_true", help="Freeze assignments without logits"
    )
    args = parser.parse_args()
    if not args.check_inputs and args.logit_dir is None:
        parser.error("--logit-dir is required unless --check-inputs is used")
    if args.n_boot < 1:
        parser.error("--n-boot must be positive")
    rows = list(read_rows(ROOT / "artifacts/lists/retrieval_v1.jsonl.gz"))
    validate_rows(rows)
    if len(rows) != 45480:
        raise ValueError(f"Expected 45480 retrieval_v1 inputs, found {len(rows)}")
    digest = request_digest(rows)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    for model in [None] if args.check_inputs else args.models:
        result = {"input_sha256": digest, "model": model}
        source = rows
        if model is not None:
            run = args.logit_dir / f"{model}" / "retrieval_v1"
            source = load_scored(rows, run, model)
            manifest = json.loads((run / "run.json").read_text())
            result["run"] = {
                k: manifest[k] for k in ("hf_revision", "code_commit", "source_sha256", "prompt")
            }
        for dataset in DATASETS:
            panel = Panel.create(source, dataset, args.generator)
            result[dataset] = panel.design() if args.check_inputs else panel.analyze(args.n_boot)
        path = args.out_dir / f"{model or 'design'}-{args.generator}.json"
        data = json.dumps(result, indent=1, allow_nan=False) + "\n"
        if path.exists() and path.read_text() != data:
            raise FileExistsError(f"Refusing to overwrite {path} with different results")
        path.write_text(data)
        print(path, flush=True)


if __name__ == "__main__":
    main()
