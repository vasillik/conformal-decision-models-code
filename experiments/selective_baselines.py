"""Exploratory routing comparisons on the existing retrieval panels.

Run from repository root with .venv/bin/python experiments/selective_baselines.py.
Inputs, roles, assignments and primary LAC/APS policies are unchanged.
All fitted gates use fit only. Exact quotas rank an unlabeled test batch.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

# Bound native libraries before importing NumPy and SciPy.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pyarrow as pa
from scipy.optimize import minimize
from scipy.special import expit, xlogy

from cdm.analysis import massive, retrieval
from cdm.conformal.calibrate import conformal_quantile
from cdm.conformal.scores import Probs, label_scores
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/baselines"
MODELS = ("clef", "qwen3.8-27b", "glide-27b", "kev-27b", "laya-421m", "karpo-31b")
CP = ("lac/pool", "lac/K_gap", "aps/pool", "aps/K_gap")
RANKERS = (
    "max_p",
    "margin",
    "entropy",
    "retrieval_gap",
    "lr_conf",
    "lr_source",
    "lr_gap",
    "lr_unsigned",
    "lr_signed",
)
N_BOOT = 2000
SEED = 20261224


def count_at(n, target):
    return int(np.floor(target * n + 0.5))


def id_key(uid):
    return hashlib.sha256(f"{SEED}/{uid}".encode()).hexdigest()


def logistic_error(x, wrong, fit):
    """L2 logistic regression. Six fit variants per request receive total weight 1."""
    center = x[fit].mean(axis=0)
    scale = x[fit].std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - center) / scale])
    design, labels = z[fit], wrong[fit].astype(float)
    if np.unique(labels).size != 2:
        raise ValueError("Both fit outcomes required")

    def objective(b):
        logits = design @ b
        penalty = b.copy()
        penalty[0] = 0
        value = (np.logaddexp(0.0, logits) - labels * logits).sum() / 6 + 0.5 * penalty @ penalty
        grad = design.T @ (expit(logits) - labels) / 6 + penalty
        return value, grad

    res = minimize(
        objective,
        np.zeros(z.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500},
    )
    if not res.success:
        raise ValueError(res.message)
    coefficients = dict(center=center.tolist(), scale=scale.tolist(), beta=res.x.tolist())
    return z @ res.x, coefficients


def aligned_margins(row, predicted):
    """Match the predicted class by label ID, never by position in the retrieval ranking."""
    options = row["options"]
    ranked = row["ranked_options"]
    if len(set(options)) != len(options) or sorted(options) != sorted(ranked):
        raise ValueError("unmatched or duplicate option IDs")
    z = row["logits"]
    if len(z) != len(options) or predicted != np.argmax(z):
        raise ValueError("inconsistent prediction")
    support = dict(zip(ranked, row["retrieval_scores"], strict=True))
    chosen = options[predicted]
    signed = support[chosen] - max(s for key, s in support.items() if key != chosen)
    logit_margin = z[predicted] - max(v for j, v in enumerate(z) if j != predicted)
    return logit_margin, signed


def rank_scores(panel, probs, wrong):
    """All scores increase with confidence, including negative log odds of error."""
    a, b = np.sort(probs.p, axis=1)[:, -2:].T
    gap = np.array([r["retrieval_scores"][0] - r["retrieval_scores"][1] for r in panel.rows])
    entropy = -xlogy(probs.p, probs.p).sum(axis=1) / np.log(panel.k)
    z = np.clip(b, 1e-8, 1 - 1e-8)
    scores = dict(max_p=b, margin=b - a, entropy=-entropy, retrieval_gap=gap)
    source = (panel.groups["generator"] == "bge").astype(float)
    x = np.column_stack(
        [
            b,
            b - a,
            entropy,
            np.log(z / (1 - z)),
            panel.k == 10,
            panel.k == 20,
            source,
            gap,
            source * gap,
        ]
    )
    fitted = {}
    for name, n in zip(RANKERS[4:7], (4, 7, 9), strict=True):
        logits, record = logistic_error(x[:, :n], wrong, panel.fit)
        scores[name] = -logits
        fitted[name] = record
    # Exploratory adaptation of Cheng et al. (2026), equations 1-3. The second
    # input is a retrieval score difference, not a separately trained SVM.
    margins, signed = np.array(
        [
            aligned_margins(row, pred)
            for row, pred in zip(panel.rows, probs.p.argmax(axis=1), strict=True)
        ]
    ).T
    for name, value in (("lr_unsigned", gap), ("lr_signed", signed)):
        logits, record = logistic_error(np.column_stack([margins, value]), wrong, panel.fit)
        scores[name] = -logits
        fitted[name] = record
    return scores, fitted


@dataclass
class Ranking:
    """A ranker with fit-derived thresholds and test ranking, neither using test labels."""

    order: np.ndarray
    cut_counts: np.ndarray
    fit_scores: np.ndarray
    fit_keys: np.ndarray

    @classmethod
    def create(cls, scores, keys, fit, test):
        ids = np.r_[fit, test]
        if len(set(keys[ids])) != len(ids) or not np.isfinite(scores[ids]).all():
            raise ValueError("duplicate IDs or nonfinite ranking")
        ranking = np.lexsort((keys[ids], -scores[ids]))
        in_fit = ranking < len(fit)
        # Operating point m accepts scores above the m-th fit score and ties up
        # to its SHA-256 key. The end points mean always defer / always accept.
        cut_counts = np.r_[0, np.cumsum(~in_fit)[in_fit]]
        cut_counts[-1] = len(test)
        fit_order = ids[ranking[in_fit]]
        return cls(ranking[~in_fit] - len(fit), cut_counts, scores[fit_order], keys[fit_order])

    def threshold(self, m):
        if m == 0 or m == len(self.fit_scores):
            return {"cut": "all" if m else "none", "tie_key": None}
        return {"cut": float(self.fit_scores[m - 1]), "tie_key": self.fit_keys[m - 1]}


def summarize(n, accepted, wrong, misses):
    if not 0 <= misses <= wrong <= accepted <= n or n == 0:
        raise ValueError("inconsistent routing counts")
    return dict(
        n=int(n),
        accepted=int(accepted),
        deferred=int(n - accepted),
        wrong=int(wrong),
        accepted_misses=int(misses),
        automation=float(accepted / n),
        errors_1000=float(1000 * wrong / n),
        risk=float(wrong / accepted) if accepted else None,
    )


def counts(accept, wrong, miss):
    return summarize(len(accept), accept.sum(), (accept & wrong).sum(), (accept & miss).sum())


def mean_losses(confidence, wrong):
    # confidence is negative log odds of error, including for retrieval misses
    return dict(
        brier=float(np.mean((expit(-confidence) - wrong.astype(float)) ** 2)),
        log_loss=float(np.mean(np.logaddexp(0.0, -confidence) + confidence * wrong)),
    )


def prefix_sum(x):
    return np.r_[0, x.cumsum()]


def ranked_points(ranking, wrong, misses):
    sorted_errors = prefix_sum(wrong[ranking.order])
    sorted_misses = prefix_sum(misses[ranking.order])

    def at(m):
        return summarize(len(wrong), m, sorted_errors[m], sorted_misses[m])

    return at


@dataclass
class Singleton:
    """One CP scoring rule at T=1. The lowest score identifies the singleton if any."""

    labels: np.ndarray
    first: np.ndarray
    second: np.ndarray
    wrong: np.ndarray
    cal_gold: np.ndarray

    @classmethod
    def create(cls, scores, truth, labels):
        gold = np.full(len(scores), np.inf)
        gold[truth.any(axis=1)] = scores[truth]
        winner = scores.argmin(axis=1)
        first, second = np.sort(scores, axis=1)[:, :2].T
        return cls(labels, first, second, ~truth[np.arange(len(scores)), winner], gold)

    def cutoffs(self, cal):
        hits = cal[np.isfinite(self.cal_gold[cal])]
        if self.labels.max() == 0:
            return np.array([conformal_quantile(self.cal_gold[hits], 0.10)])
        return np.array(
            [
                conformal_quantile(self.cal_gold[hits[self.labels[hits] == j]], 0.10)
                for j in range(int(self.labels.max()) + 1)
            ]
        )

    def accepted(self, idx, q):
        thresholds = q[self.labels[idx]]
        return (self.first[idx] <= thresholds) & (self.second[idx] > thresholds)


def policies(panel, probs):
    massive_data = panel.dataset == "massive"
    seed = (
        [massive.SEED, 1]
        if massive_data
        else [retrieval.SEED, 1, retrieval.DATASETS.index(panel.dataset)]
    )
    result = {}
    for method in ("lac", "aps"):
        scores = label_scores(method, probs, np.random.default_rng(seed))
        for rule in ("pool", "K_gap"):
            labels = np.unique(panel.groups[rule], return_inverse=True)[1]
            result[method + "/" + rule] = Singleton.create(scores, panel.truth, labels)
    return result


def compare_to_archive(panel, ref, policy, scope, outcome):
    expected = ref["raw"][policy]["metrics"][scope]
    keys = {
        "n": "n",
        "accepted": "accepted",
        "wrong": "wrong_singleton",
        "accepted_misses": "accepted_without_gold",
    }
    if not all(outcome[k] == expected[v] for k, v in keys.items()):
        raise ValueError(f"{panel.dataset} {scope} {policy}: original CP counts disagree")


def weighted_errors(weights, errors, orders, targets):
    """Error counts for exact quotas with repeated identical rows in a worker bootstrap."""
    if np.any(np.asarray(targets) > weights.sum()) or np.min(targets) < 0:
        raise ValueError("invalid test quota")
    cumulative = np.cumsum(weights[orders], axis=1)
    mistakes = np.cumsum((weights * errors)[orders], axis=1)
    values = []
    for order, count, total in zip(orders, cumulative, mistakes, strict=True):
        idx = np.searchsorted(count, targets)
        values.append(total[idx] - (count[idx] - targets) * errors[order[idx]])
    return np.array(values)


def contrasts(ordered_counts, ordered_mistakes, cp_counts, cp_mistakes, quota_errors, n):
    """Paired differences per thousand. Fixed quota uses no test labels for selection."""
    rates = 1000 * (quota_errors[:, : len(CP)] - cp_mistakes) / n
    fixed = quota_errors[:, -1]
    result = {}
    for j, key in enumerate(CP):
        for i, name in enumerate(RANKERS):
            result[key, name, "quota", "errors_1000"] = rates[i, j]
            result[key, name, "fit", "errors_1000"] = (
                1000 * (ordered_mistakes[i, j] - cp_mistakes[j]) / n
            )
            result[key, name, "fit", "automation_pp"] = (
                100 * (ordered_counts[i, j] - cp_counts[j]) / n
            )
    for positive, negative in [
        ("lr_gap", "lr_source"),
        ("lr_gap", "lr_conf"),
        ("lr_gap", "max_p"),
        ("lr_signed", "lr_unsigned"),
        ("lr_signed", "lr_gap"),
        ("lr_signed", "max_p"),
    ]:
        result[negative, positive, "quota80", "errors_1000"] = (
            1000 * (fixed[RANKERS.index(positive)] - fixed[RANKERS.index(negative)]) / n
        )
    return result


def bootstrap(panel, cp, fit, test, rankings, wrong, scores, n_boot):
    """Keep fit classifiers fixed. Refit CP and match each CP automation on fit at every draw."""
    orders = np.array([rankings[m].order for m in RANKERS])
    lookups = np.array([rankings[m].cut_counts for m in RANKERS])
    # K20 views for the K-gap rule: K5 and K10 thresholds have no bearing on the endpoint.
    cp_arrays = []
    for key in CP:
        obj = cp[key]
        is_pool = key.endswith("/pool")
        upper = panel.groups["K_gap"] == "20/high"
        group = np.where(upper, 1, 0) if not is_pool else np.zeros(len(panel.k), dtype=int)
        valid = np.isfinite(obj.cal_gold)
        if not is_pool:
            valid &= panel.k == 20
        selectors = [valid & (group == g) for g in (range(1) if is_pool else range(2))]
        cp_arrays.append((obj, selectors, group[fit], group[test]))
    points = {}
    for name in ("lr_source", "lr_gap", "lr_unsigned", "lr_signed"):
        points[name] = (expit(-scores[name][test]) - wrong[test].astype(float)) ** 2

    def estimate(cal, weights):
        n = weights.sum()
        cp_counts = []
        cp_wrong = []
        fit_m = []
        for obj, selectors, gfit, gtest in cp_arrays:
            q = np.array(
                [conformal_quantile(obj.cal_gold[cal[mask[cal]]], 0.1) for mask in selectors]
            )
            af = (obj.first[fit] <= q[gfit]) & (obj.second[fit] > q[gfit])
            at = (obj.first[test] <= q[gtest]) & (obj.second[test] > q[gtest])
            fit_m.append(af.sum())
            cp_counts.append(weights[at].sum())
            cp_wrong.append(weights[at & obj.wrong[test]].sum())
        cp_counts, cp_wrong = np.array(cp_counts), np.array(cp_wrong)
        indices = lookups[:, fit_m]
        ordered_counts = np.take_along_axis(
            np.c_[np.zeros(len(orders), dtype=int), np.cumsum(weights[orders], axis=1)],
            indices,
            axis=1,
        )
        ordered_wrong = np.take_along_axis(
            np.c_[
                np.zeros(len(orders), dtype=int), np.cumsum((weights * wrong[test])[orders], axis=1)
            ],
            indices,
            axis=1,
        )
        exact = weighted_errors(weights, wrong[test], orders, np.r_[cp_counts, count_at(n, 0.8)])
        out = contrasts(ordered_counts, ordered_wrong, cp_counts, cp_wrong, exact, n)
        out["lr_source", "lr_gap", "all", "brier"] = (
            np.dot(weights, points["lr_gap"] - points["lr_source"]) / n
        )
        out["lr_unsigned", "lr_signed", "all", "brier"] = (
            np.dot(weights, points["lr_signed"] - points["lr_unsigned"]) / n
        )
        return out

    point = estimate(panel.cal, np.ones(len(test), dtype=int))
    positions = np.empty(len(panel.rows), dtype=int)
    positions[test] = np.arange(len(test))
    samples = massive.paired_samples(
        panel.cal, test.reshape(-1, 2), panel.workers, n_boot, "worker"
    )
    draws = np.empty((n_boot, len(point)))
    for rep, (cal, sampled) in enumerate(samples):
        weights = np.bincount(positions[sampled.ravel()], minlength=len(test))
        draws[rep] = list(estimate(cal, weights).values())
    if not np.isfinite(draws).all():
        raise ValueError("undefined worker replicate")
    bounds = np.quantile(draws, [0.025, 0.975], axis=0)
    for i, ((ref, ranker, choice, metric), value) in enumerate(point.items()):
        yield dict(
            reference=ref,
            ranker=ranker,
            mode=choice,
            metric=metric,
            delta=value,
            lo95=bounds[0, i],
            hi95=bounds[1, i],
            defined=n_boot,
        )


def analyze(panel, ref, model, products, n_boot):
    probs = Probs.from_logits([r["logits"] for r in panel.rows])
    keys = np.array([id_key(r["item_id"]) for r in panel.rows])
    wrong = ~panel.truth[np.arange(len(panel.rows)), probs.p.argmax(axis=1)]
    miss = ~panel.truth.any(axis=1)
    scores, fitted = rank_scores(panel, probs, wrong)
    cp = policies(panel, probs)
    dataset = panel.dataset
    products["models"][f"{dataset}/{model}"] = fitted
    for scope in ("all", "K20"):

        def restrict(idx, scope=scope):
            return idx if scope == "all" else idx[panel.k[idx] == 20]

        fit, test = restrict(panel.fit), restrict(panel.test)
        fixed = dict(dataset=dataset, model=model, scope=scope)
        anchors = {}
        for policy, obj in cp.items():
            q = obj.cutoffs(panel.cal)
            fit_m = int(obj.accepted(fit, q).sum())
            accepted = obj.accepted(test, q)
            result = counts(accepted, obj.wrong[test], miss[test])
            compare_to_archive(panel, ref, policy, scope, result)
            anchors[policy] = (fit_m, result["accepted"])
            products["singleton"].append(
                dict(
                    **fixed,
                    policy=policy,
                    fit_n=len(fit),
                    fit_m=fit_m,
                    fit_rate=fit_m / len(fit),
                    **result,
                )
            )
        rankings = {}
        for name, val in scores.items():
            ranking = Ranking.create(val, keys, fit, test)
            rankings[name] = ranking
            at = ranked_points(ranking, wrong[test], miss[test])
            row = dict(**fixed, ranker=name)
            if name.startswith("lr_"):
                products["losses"].append(dict(**row, **mean_losses(val[test], wrong[test])))
            for target in range(5, 101, 5):
                m = count_at(len(fit), target / 100)
                for mode, n in [
                    ("fit", ranking.cut_counts[m]),
                    ("quota", count_at(len(test), target / 100)),
                ]:
                    products["curves"].append(
                        dict(
                            **row,
                            mode=mode,
                            target=target / 100,
                            **(
                                ranking.threshold(m)
                                if mode == "fit"
                                else {"cut": None, "tie_key": None}
                            ),
                            **at(n),
                        )
                    )
            for policy, (m, k) in anchors.items():
                for mode, n in [("fit", ranking.cut_counts[m]), ("quota", k)]:
                    item = at(n)
                    products["matched"].append(
                        dict(
                            **row,
                            reference=policy,
                            mode=mode,
                            fit_n=len(fit),
                            fit_m=m,
                            cp_accepted=k,
                            delta_pp=100 * (n - k) / len(test),
                            **item,
                            **(
                                ranking.threshold(m)
                                if mode == "fit"
                                else {"cut": None, "tie_key": None}
                            ),
                        )
                    )
        if n_boot and dataset == "massive" and scope == "K20":
            for contrast in bootstrap(panel, cp, fit, test, rankings, wrong, scores, n_boot):
                products["uncertainty"].append(dict(**fixed, **contrast))


def load_panel(model, task):
    run = ROOT / "results/logits" / model / task
    rows = list(read_rows(ROOT / f"artifacts/lists/{task}.jsonl.gz"))
    if task == "massive_v1":
        path = ROOT / "results/massive" / f"{model}.json"
        data = massive.load_scored(rows, run, model)
        yield (
            massive.MassivePanel.create(data, massive.load_workers()),
            json.loads(path.read_text()),
        )
    else:
        results = ROOT / "results"
        base = results / "retrieval"
        ref = json.loads((base / f"{model}-both.json").read_text())
        data = retrieval.load_scored(rows, run, model)
        for dataset in retrieval.DATASETS:
            yield retrieval.Panel.create(data, dataset), ref[dataset]


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    products = {k: [] for k in ("singleton", "curves", "matched", "losses", "uncertainty")}
    products["models"] = {}
    for task in ("massive_v1", "retrieval_v1"):
        for model in MODELS:
            for panel, ref in load_panel(model, task):
                print(panel.dataset, model, flush=True)
                analyze(panel, ref, model, products, N_BOOT)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "models.json").write_text(
        json.dumps(products.pop("models"), indent=1, allow_nan=False) + "\n"
    )
    for key, rows in products.items():
        with (OUT / f"{key}.csv").open("w", newline="") as file:
            table = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
            table.writeheader()
            table.writerows(rows)


if __name__ == "__main__":
    main()
