"""Sample labels from a softmax distribution with a variable number of candidates.

Run with ``python -m cdm.conformal.toy`` to compare pooled and size-specific
calibration when the class probabilities are correct by construction.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from cdm.conformal.procedures import run_procedure
from cdm.conformal.scores import Probs

K_VALUES = (4, 5, 8, 10)
K_WEIGHTS = (0.4, 0.2, 0.2, 0.2)


@dataclass
class ToyData:
    probs: Probs
    gold: np.ndarray
    k: np.ndarray


def sample(
    n: int,
    rng: np.random.Generator,
    sigma: float = 1.0,
    boost: float = 2.0,
    k_values=K_VALUES,
    k_weights=K_WEIGHTS,
) -> ToyData:
    k = rng.choice(np.asarray(k_values), size=n, p=np.asarray(k_weights))
    logits = []
    for ki in k:
        z = rng.normal(0.0, sigma, size=ki)
        z[rng.integers(ki)] += boost
        logits.append(z)
    probs = Probs.from_logits(logits)
    # label ~ the model's own softmax
    u = rng.uniform(size=n)[:, None]
    gold = (np.cumsum(probs.p, axis=1) < u).sum(axis=1)
    gold = np.minimum(gold, k - 1)
    return ToyData(probs, gold, k)


def run(seeds: int = 10, n_cal: int = 4000, n_test: int = 10000, alpha: float = 0.1, **gen):
    """Return {(method, grouping): {"marginal": cov, K: (cov, size)}} averaged over seeds."""
    acc: dict = {}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        cal, test = sample(n_cal, rng, **gen), sample(n_test, rng, **gen)
        for method in ("lac", "aps"):
            for grouping in ("pooled", "mondrian"):
                res = run_procedure(
                    method,
                    grouping,
                    alpha,
                    cal.probs,
                    cal.gold,
                    test.probs,
                    rng,
                    cal_groups=cal.k.tolist(),
                    test_groups=test.k.tolist(),
                )
                covered = res.sets[np.arange(test.probs.n), test.gold]
                size = res.set_size
                row = acc.setdefault((method, grouping), {"marginal": []})
                row["marginal"].append(covered.mean())
                for kv in sorted(set(test.k.tolist())):
                    m = test.k == kv
                    row.setdefault(kv, []).append((covered[m].mean(), size[m].mean()))
    out = {}
    for key, row in acc.items():
        out[key] = {"marginal": float(np.mean(row["marginal"]))}
        for kv, vals in row.items():
            if kv != "marginal":
                arr = np.asarray(vals)
                out[key][kv] = (float(arr[:, 0].mean()), float(arr[:, 1].mean()))
    return out


def format_table(res: dict) -> str:
    ks = sorted(k for k in next(iter(res.values())) if k != "marginal")
    lines = ["| Method | Marginal | " + " | ".join(f"K={k} cov / size" for k in ks) + " |"]
    lines.append("|---" * (len(ks) + 2) + "|")
    for (method, grouping), row in res.items():
        cells = [f"{row[k][0]:.3f} / {row[k][1]:.2f}" for k in ks]
        name = f"{method.upper()} {grouping}"
        lines.append(f"| {name} | {row['marginal']:.3f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--boost", type=float, default=2.0)
    p.add_argument("--seeds", type=int, default=10)
    a = p.parse_args(argv)
    print(format_table(run(seeds=a.seeds, sigma=a.sigma, boost=a.boost)))


if __name__ == "__main__":
    main()
