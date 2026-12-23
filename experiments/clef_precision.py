"""Audit the optional Clef bf16 readout against the primary fp32 head on shared states.

Recompute the thresholds for each precision. Do not mix logits in the main analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from cdm.analysis.massive import MassivePanel, load_workers, primary_result
from cdm.analysis.retrieval import DATASETS, SEED, Panel, load_scored
from cdm.conformal.calibrate import prediction_sets
from cdm.conformal.scores import Probs, label_scores
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]


def errors(a, b):
    diff = np.abs(a - b)
    return dict(
        mean_tv=float(np.mean(diff.sum(1) / 2)),
        p99=float(np.quantile(diff.max(1), 0.99)),
        maximum=float(diff.max()),
        argmax_changes=int((a.argmax(1) != b.argmax(1)).sum()),
    )


def development():
    folder = ROOT / "results/logits/clef/retrieval_v1"
    result = {}
    rows = load_scored(
        list(read_rows(ROOT / "artifacts/lists/retrieval_v1.jsonl.gz")), folder, "clef"
    )
    files = sorted(folder.glob("shard_*.parquet"))
    alt = pq.read_table(files, columns=["item_id", "release_logits"]).to_pylist()
    alt = {r["item_id"]: r["release_logits"] for r in alt}
    assert len(alt) == len(rows)
    for r in rows:
        other = alt[r["item_id"]]
        if other is None or len(other) != r["K"] or not np.isfinite(other).all():
            raise ValueError(f"{folder}: missing Clef bf16 readout")
        r["alt"] = other
    for ds in DATASETS:
        panel = Panel.create(rows, ds)
        s = {}
        idx = panel.test
        top20 = panel.test_slices()["K20"]
        preds = [Probs.from_logits([r[f] for r in panel.rows]) for f in ("logits", "alt")]
        s["discrepancies"] = errors(preds[0].p[idx], preds[1].p[idx])
        s["test_lists"] = len(idx)
        for method in ["lac", "aps"]:
            for rule in ["pool", "K_gap"]:
                items = []
                for prob in preds:
                    rng = np.random.default_rng([SEED, 1, DATASETS.index(ds)])
                    scores = label_scores(method, prob, rng)
                    table, q = panel.calibrate(scores, rule)
                    chosen = prediction_sets(scores[idx], prob.mask[idx], q)
                    items.append(chosen)
                first, second = items
                s[f"{method}/{rule}"] = {
                    "fp32": panel.summary(first, panel.test_slices()),
                    "bf16": panel.summary(second, panel.test_slices()),
                    "sets_changed": int(np.any(first != second, axis=1).sum()),
                    "singleton_changed": int(((first.sum(1) == 1) != (second.sum(1) == 1)).sum()),
                    "k20_singleton_changed": int(
                        ((first[top20].sum(1) == 1) != (second[top20].sum(1) == 1)).sum()
                    ),
                }
        for precision in ("fp32", "bf16"):
            s["k20_delta_" + precision] = {}
            for key in ["automation", "coverage", "selective_risk", "coverage_if_retrieved"]:
                a = s["lac/pool"][precision]["K20"][key]
                b = s["lac/K_gap"][precision]["K20"][key]
                s["k20_delta_" + precision][key] = (
                    b - a if a is not None and b is not None else None
                )
        print(ds, s["discrepancies"], s["k20_delta_fp32"], s["k20_delta_bf16"])
        result[ds] = s
    return result


def held_out():
    folder = ROOT / "results/logits/clef/massive_v1"
    rows = list(read_rows(ROOT / "artifacts/lists/massive_v1.jsonl.gz"))
    from cdm.analysis import massive

    primary = massive.load_scored(rows, folder, "clef")
    fb = pq.read_table(
        sorted(folder.glob("shard_*.parquet")), columns=["item_id", "release_logits"]
    )
    ref = {row["item_id"]: row["release_logits"] for row in fb.to_pylist()}
    if not all(
        ref[r["item_id"]] is not None
        and len(ref[r["item_id"]]) == r["K"]
        and np.isfinite(ref[r["item_id"]]).all()
        for r in rows
    ):
        raise ValueError("missing BF16 readouts")
    alt = [dict(row, logits=ref[row["item_id"]]) for row in primary]
    workers = load_workers()
    test = [r["split"] == "test" for r in rows]
    x, y = [Probs.from_logits([r["logits"] for r in records]).p[test] for records in [primary, alt]]
    raw = json.loads((ROOT / "results/massive/clef.json").read_text())
    bf16 = MassivePanel.create(alt, workers).analyze(2000)
    result = {
        "scope": "secondary sensitivity on the same backbone states",
        "test_lists": len(x),
        "max_probability_change": float(np.abs(x - y).max()),
        "top1_changes": int((x.argmax(1) != y.argmax(1)).sum()),
        "primary_fp32": raw["primary"],
        "bf16_diagnostic": primary_result("clef", bf16["K20"]),
        "fp32_automation_delta": raw["K20"]["worker"]["K_gap_minus_pool"]["automation"],
        "bf16_automation_delta": bf16["K20"]["worker"]["K_gap_minus_pool"]["automation"],
    }
    return result


if __name__ == "__main__":
    reports = {**development(), "massive": held_out()}
    path = ROOT / "results/replication/clef-precision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    print(path)
