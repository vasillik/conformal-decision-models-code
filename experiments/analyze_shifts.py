"""CPU checks for K-mixture shifts, generator changes, unseen K and HCP.

From the repo root: .venv/bin/python experiments/analyze_shifts.py
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from cdm.analysis.paired import SEED, Draw, K, Scores
from cdm.analysis.shifts import MIXES, cell_metrics, summarize
from cdm.conformal.scores import Probs, label_scores
from paired_study import MODELS, REPS, ROOT, load_lists, load_model

OUT = ROOT / "results/shifts"
ALPHA = 0.1


def aggregate(records, reference, method):
    arrays = {key: np.array(values) for key, values in records.items()}
    for key, original in [("pool", "pool"), ("mondrian_k", "K"), ("mondrian_joint", "joint")]:
        ref = reference[f"{method}/{original}"]
        for i, metric in enumerate(
            ["coverage", "size", "empty", "singleton", "wrong_single", "full"]
        ):
            np.testing.assert_allclose(
                arrays[key][:, :, i].mean(axis=0), ref[metric]["mean"][:6], atol=1e-12, rtol=0
            )
    np.testing.assert_array_equal(arrays["weighted_uniform"], arrays["pool"])
    coverage_by_cell = {k: v[:, :, 0].mean(axis=0).tolist() for k, v in arrays.items()}
    mixture = {}
    for name, weights in MIXES.items():
        mixture[name] = {
            k: summarize(
                arrays[k if k != "weighted" else f"weighted_{name}"], np.repeat(weights, 2)
            )
            for k in ("pool", "mondrian_k", "mondrian_joint", "weighted")
        }
    return {
        "coverage_by_test_cell": coverage_by_cell,
        "mixtures": mixture,
        "cluster_control": {k: summarize(arrays[k], np.ones(6)) for k in ("naive_all", "hcp")},
        "generator_transfer": {
            name: {
                str(k): summarize(arrays["swap"], (K == k) & (np.arange(6) % 2 == target))
                for k in K[::2]
            }
            for target, name in enumerate(("nearest_to_random", "random_to_nearest"))
        },
        "unseen_k": {
            str(k): {
                rule: summarize(arrays[f"unseen_{rule}"], K == k) for rule in ("pool", "mondrian_k")
            }
            for k in K[::2]
        },
    }


def experiment(p, gold, draws, ref):
    fixed = Scores.create(label_scores("lac", p), gold, p.mask)
    logs = {"lac": defaultdict(list), "aps": defaultdict(list)}
    for rep, draw in enumerate(draws):
        rng = np.random.default_rng([SEED, rep, 1])
        aps = Scores.create(label_scores("aps", p, rng), gold, p.mask)
        for method, scores in [("lac", fixed), ("aps", aps)]:
            for key, values in cell_metrics(scores, draw, rep, ALPHA).items():
                logs[method][key].append(values)
    return {method: aggregate(records, ref, method) for method, records in logs.items()}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so input checks remain active")
    result = {
        "alpha": ALPHA,
        "temperature": 1,
        "seed": SEED,
        "reps": REPS,
        "cell_order": ["R5", "N5", "R10", "N10", "R20", "N20"],
        "k_masses": MIXES,
        "datasets": {},
    }
    for dataset in ("clinc150", "banking77"):
        rows = load_lists(dataset)
        gold = np.array([r["gold_idx"] for r in rows if r["split"] != "fit"])
        n_cal = sum(r["split"] == "cal" for r in rows) // 6
        draws = [Draw.sample(len(gold) // 6, n_cal, rep) for rep in range(REPS)]
        data = {"n_cal": n_cal, "n_test": len(draws[0].test), "models": {}}
        result["datasets"][dataset] = data
        for model in MODELS:
            print(dataset, model, flush=True)
            z, run = load_model(dataset, model, rows)
            ref = json.loads((ROOT / f"results/paired/{dataset}-{model}.json").read_text())
            if ref["run"]["shards_sha256"] != run["shards_sha256"]:
                raise ValueError(f"{dataset}/{model} does not match the paired archive")
            data["models"][model] = {
                "shards_sha256": run["shards_sha256"],
                **experiment(Probs.from_logits(z), gold, draws, ref["results"]),
            }
    payload = json.dumps(result, allow_nan=False, indent=1) + "\n"
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(payload)


if __name__ == "__main__":
    main()
