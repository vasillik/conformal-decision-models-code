"""Two independent checks on pooled LAC: request bootstrap and nonempty sets."""

from __future__ import annotations

import json

import numpy as np

from cdm.analysis.paired import SEED, Draw, measure
from cdm.conformal.calibrate import conformal_quantile
from cdm.conformal.scores import Probs
from paired_study import MODELS, OUT, REPS, load_lists, load_model


def bootstrap(scores, cal, test, reps=5000):
    """Fixed split. Resample each request with its assigned calibration variant
    or its entire test panel. Recompute the threshold in every replicate.
    """
    s = scores.reshape(-1, 6)
    rng = np.random.default_rng([SEED, 200, 0])
    x = s[cal, rng.integers(6, size=len(cal))]
    y = s[test]
    rng = np.random.default_rng([SEED, 200, 1])
    gaps = []
    for i in range(reps + 1):
        a = x if i == 0 else rng.choice(x, size=len(x))
        b = y if i == 0 else y[rng.integers(len(y), size=len(y))]
        hit = (b <= conformal_quantile(a, 0.1)).mean(axis=0)
        gaps.append([hit[4] - hit[5], hit[0] - hit[4], 2 * hit[4] - hit[5] - hit[0]])
    return {
        "gaps": gaps[0],
        "ci": np.quantile(gaps[1:], [0.025, 0.975], axis=0).tolist(),
        "reps": reps,
    }


def nonempty(p, gold, scores, n_cal):
    top = p.p.argmax(axis=1)
    correct = top == gold
    peak = p.p.max(axis=1)
    values = []
    for rep in range(REPS):
        draw = Draw.sample(len(scores) // 6, n_cal, rep)
        q = conformal_quantile(scores[draw.calibration], 0.1)
        hit = (scores <= q) | ((1 - peak > q) & correct)
        size = np.maximum(1, ((1 - p.p <= q) & p.mask).sum(axis=1))
        values.append(measure(hit.reshape(-1, 6)[draw.test], size.reshape(-1, 6)[draw.test]))
    return {k: np.mean([v[k] for v in values], axis=0).tolist() for k in values[0]}


def main():
    report = {}
    for dataset in ["clinc150", "banking77"]:
        rows = load_lists(dataset)
        eval_rows = [r for r in rows if r["split"] != "fit"]
        gold = np.array([r["gold_idx"] for r in eval_rows])
        cal = np.array([r["split"] == "cal" for r in eval_rows[::6]])
        for model in [*MODELS, "laya-421m", "karpo-31b"]:
            z, _ = load_model(dataset, model, rows)
            p = Probs.from_logits(z)
            s = 1 - p.p[np.arange(len(gold)), gold]
            report[f"{dataset}-{model}"] = {
                "nonempty": nonempty(p, gold, s, cal.sum()),
                "fixed": bootstrap(s, np.flatnonzero(cal), np.flatnonzero(~cal)),
            }
    (OUT / "checks.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
