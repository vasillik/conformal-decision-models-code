"""Freeze MASSIVE role IDs or compute paired LAC/APS estimates and cluster intervals on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cdm.analysis.massive import (
    PRIMARY_MODELS,
    ROOT,
    ROSTER,
    MassivePanel,
    check_roster,
    load_scored,
    load_workers,
    primary_result,
    request_digest,
)
from cdm.models.request import read_rows


def save(path, data):
    body = (json.dumps(data, indent=1, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != body:
            raise FileExistsError(f"refusing to overwrite {path}")
    else:
        with path.open("xb") as f:
            path.chmod(0o600)
            f.write(body)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=PRIMARY_MODELS)
    parser.add_argument("--logit-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    if not args.check_inputs and args.logit_dir is None:
        parser.error("--logit-dir is required unless --check-inputs is used")
    if len(set(args.models)) != len(args.models) or args.n_boot < 1:
        parser.error("provide each model once and a positive bootstrap count")
    source = ROOT / "artifacts/lists/massive_v1.jsonl.gz"
    rows = list(read_rows(source))
    check_roster(rows)
    workers = load_workers()
    panel = MassivePanel.create(rows, workers)
    manifest = json.loads((ROOT / "artifacts/lists/massive_v1_report.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("MASSIVE inputs differ from the build manifest")
    hashes = {
        "input_sha256": request_digest(rows),
        "lists_sha256": manifest["sha256"],
        "worker_mapping_sha256": manifest["worker_mapping_sha256"],
        "roles_sha256": manifest["config"]["roles_sha256"],
    }
    args.out_dir.mkdir(exist_ok=True, parents=True)
    if args.check_inputs:
        assigned = {
            role: [r["item_id"] for r in panel.rows if r["split"] == role] for role in ROSTER
        }
        save(
            args.out_dir / "design.json", {**hashes, "design": panel.design(), "assigned": assigned}
        )
        return
    for model in args.models:
        run = args.logit_dir / f"{model}" / "massive_v1"
        scored = load_scored(rows, run, model)
        manifest_sha256 = hashlib.sha256((run / "run.json").read_bytes()).hexdigest()
        result = MassivePanel.create(scored, workers).analyze(args.n_boot)
        save(
            args.out_dir / f"{model}.json",
            {
                "model": model,
                **hashes,
                "manifest_sha256": manifest_sha256,
                "primary": primary_result(model, result["K20"]),
                **result,
            },
        )


if __name__ == "__main__":
    main()
