"""Exploratory Laya temperature sensitivity on the same recorded score vectors.

The release API further rounds probabilities. We isolate its temperature change
and explicitly do not emulate the rounding, select a policy or refit temperatures.
"""

import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from cdm.analysis.massive import MassivePanel, load_scored, load_workers
from cdm.analysis.paired import Draw
from cdm.analysis.retrieval import Panel
from cdm.analysis.retrieval import load_scored as read_retrieved
from cdm.conformal.scores import Probs
from cdm.models.request import read_rows
from paired_study import experiment, load_lists, load_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = "laya-421m"
BASE = ROOT / "results/logits"
OUT = ROOT / "results/replication"
# Pinned Laya rl_agent_config.json, temperature_by_options for choice:3-5, 6-10, 11+.
TEMPERATURES = {5: 1.7601518630981445, 10: 1.0000158548355103, 20: 0.10058280825614929}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    t = TEMPERATURES
    result = {"temperatures": t, "rounding": False, "controlled": {}}
    for ds in ["clinc150", "banking77"]:
        rows = load_lists(ds)
        logits, _ = load_model(ds, MODEL, rows)
        pool = [r for r in rows if r["split"] != "fit"]
        cal = sum(r["split"] == "cal" for r in pool) // 6
        draws = [Draw.sample(len(pool) // 6, cal, i) for i in range(200)]
        p = Probs.from_logits(logits, temperature=np.array([t[r["K"]] for r in pool]))
        y = np.array([r["gold_idx"] for r in pool])
        result["controlled"][ds] = experiment(p, y, draws, {"pool": np.zeros(6, dtype=int)}, False)
    for ds in ["retrieval_v1", "massive_v1"]:
        path = BASE / MODEL / ds
        rows = list(read_rows(ROOT / f"artifacts/lists/{ds}.jsonl.gz"))
        records = (load_scored if ds == "massive_v1" else read_retrieved)(rows, path, MODEL)
        for r in records:
            r["logits"] = np.asarray(r["logits"]) / t[r["K"]]
        for name in ["massive"] if ds == "massive_v1" else ["clinc150", "banking77"]:
            panel = (
                MassivePanel.create(records, load_workers())
                if ds == "massive_v1"
                else Panel.create(records, name)
            )
            r = panel.analyze(1)["raw"]
            result[name] = {
                rule: {s: r[rule]["metrics"][s] for s in ["all", "K5", "K10", "K20"]}
                for rule in ["lac/pool", "lac/K", "aps/pool"]
            }
            # For very small p, 1-p may round to 1 even though p remains positive.
            # -log(p) is a monotone transform of LAC and avoids this subtraction.
            z = np.full((len(panel.rows), 20), -np.inf)
            for i, row in enumerate(panel.rows):
                z[i, : row["K"]] = row["logits"]
            stable = -log_softmax(z, axis=1)
            for rule in ["pool", "K"]:
                _, cut = panel.calibrate(stable, rule)
                sets = (stable[panel.test] <= cut[:, None]) & np.isfinite(z[panel.test])
                summaries = panel.summary(sets, panel.test_slices())
                result[name]["stable_lac/" + rule] = {
                    k: summaries[k] for k in ("all", "K5", "K10", "K20")
                }
                print(
                    name,
                    rule,
                    "q",
                    r["lac/" + rule]["thresholds"],
                    "stable K20",
                    summaries["K20"]["coverage_if_retrieved"],
                    "full",
                    summaries["K20"]["full"],
                )
            print(
                name,
                [
                    round(result[name]["lac/pool"][x]["coverage_if_retrieved"] * 100, 2)
                    for x in ["all", "K5", "K10", "K20"]
                ],
                flush=True,
            )
    (OUT / "laya-temperature.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
