"""Selective risk on one independently assigned retrieval list per request.

The inference target is a uniformly drawn (retriever, K) per new request.
The binomial tests require independent identically distributed requests. The
fixed benchmark splits are an empirical audit of this procedure.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta, binom

from cdm.conformal.calibrate import conformal_quantile, prediction_sets
from cdm.conformal.scores import Probs, label_scores

MODELS = ("clef", "qwen3.8-27b", "kev-27b", "glide-27b")
CORPORA = ("clinc150", "banking77")
SPLITS = ("fit", "cal", "test")
CELLS = tuple((k, g) for k in (5, 10, 20) for g in ("tfidf", "bge"))
SEED = 20261221
TARGETS = (0.05, 0.10)
DELTA = 0.05
ALPHA = 0.10
# Keep the entire family fixed even when only some checkpoints are available.
GRID = tuple(i / 100 for i in range(0, 100, 5)) + (
    0.96,
    0.97,
    0.98,
    0.99,
    0.995,
    0.999,
    0.9995,
    0.9999,
    0.99999,
    0.999999,
)
FAMILY_SIZE = len(MODELS) * len(CORPORA) * len(TARGETS) * len(GRID)
CUTOFF = DELTA / FAMILY_SIZE


def upper_error(errors: int, n: int, delta: float) -> float | None:
    """One-sided Clopper-Pearson upper bound conditional on the number accepted."""
    if not n:
        return None
    if errors == n:
        return 1.0
    return float(beta.isf(delta, errors + 1, n - errors))


@dataclass(frozen=True)
class Sample:
    probs: Probs
    gold: np.ndarray  # object array; a miss stays None and cannot equal any prediction
    stream: tuple[int, ...]
    assignment: dict

    @classmethod
    def draw(cls, grouped, split, dataset):
        stream = (SEED, CORPORA.index(dataset), SPLITS.index(split))
        rng = np.random.default_rng([*stream, 0])
        indices = rng.integers(len(CELLS), size=len(grouped))
        rows = [grouped[b][CELLS[i]] for b, i in zip(sorted(grouped), indices, strict=True)]
        if not rows:
            raise ValueError(f"{dataset}: empty {split} split")
        assignment = {
            "selected_ids_sha256": hashlib.sha256(
                "\n".join(r["item_id"] for r in rows).encode()
            ).hexdigest(),
            "by_cell": dict(Counter(f"{r['composition']}/{r['K']}" for r in rows)),
            "requests": len(rows),
            "retrieval_misses": sum(r["gold_idx"] is None for r in rows),
        }
        probs = Probs.from_logits([r["logits"] for r in rows])
        return cls(probs, np.array([r["gold_idx"] for r in rows], dtype=object), stream, assignment)

    @property
    def confidence(self):
        return self.probs.p.max(axis=1)

    def report(self, accepted, predictions, delta=DELTA):
        n = int(accepted.sum())
        errors = int(np.sum(accepted & (predictions != self.gold)))
        return {
            "requests": self.probs.n,
            "accepted": n,
            "deferred": self.probs.n - n,
            "errors": errors,
            "accepted_retrieval_misses": int(np.sum(accepted & ~self.hits())),
            "automation": n / self.probs.n,
            "risk": errors / n if n else None,
            "risk_undefined_reason": None if n else "no_acceptances",
            "risk_upper": upper_error(errors, n, delta),
            "upper_delta": delta,
        }

    def hits(self):
        return np.fromiter((g is not None for g in self.gold), dtype=bool)

    def max_p(self, threshold, delta=DELTA):
        accept = (
            self.confidence >= threshold
            if threshold is not None
            else np.zeros(self.probs.n, dtype=bool)
        )
        return self.report(accept, self.probs.p.argmax(axis=1), delta)

    def scores(self, method):
        return label_scores(method, self.probs, np.random.default_rng([*self.stream, 1]))

    def singleton(self, method, q):
        sets = prediction_sets(self.scores(method), self.probs.mask, q)
        return sets.sum(axis=1) == 1, sets.argmax(axis=1)


def assign(rows: list[dict], dataset: str) -> dict[str, Sample]:
    """Group before sampling. Reject incomplete panels instead of reweighting them."""
    splits = {name: defaultdict(dict) for name in (*SPLITS, "excluded")}
    membership = {}
    seen = set()
    for r in rows:
        b, split, k = r["base_id"], r["split"], r["K"]
        if not b.startswith(dataset + ":"):
            continue
        if split not in splits or membership.setdefault(b, split) != split:
            raise ValueError(f"invalid or mixed splits for {b}")
        cell = (k, r["composition"])
        group = splits[split][b]
        if cell in group or r["item_id"] in seen:
            raise ValueError(f"duplicate retrieval row for {b}")
        seen.add(r["item_id"])
        gold = r["gold_idx"]
        if gold is not None and not 0 <= gold < k:
            raise ValueError(f"invalid gold index for {b}")
        if len(r["logits"]) != k or not np.isfinite(r["logits"]).all():
            raise ValueError(f"invalid logits for {b}")
        group[cell] = r
    for groups in splits.values():
        for b, group in groups.items():
            if group.keys() != set(CELLS):
                raise ValueError(f"incomplete retrieval panel for {b}")
    return {s: Sample.draw(splits[s], s, dataset) for s in SPLITS}


def learn_then_test(cal: Sample) -> tuple[list[dict], dict]:
    """Test H0: error among accepted >= target. No acceptance cannot reject H0."""
    curve = []
    selected = {str(r): None for r in TARGETS}
    for t in GRID:
        counts = cal.max_p(t, CUTOFF)
        n, errors = counts["accepted"], counts["errors"]
        p = {str(r): float(binom.cdf(errors, n, r)) if n else 1.0 for r in TARGETS}
        curve.append({"threshold": t, **counts, "p_values": p})
        for key, value in p.items():
            if selected[key] is None and value <= CUTOFF:
                # The smallest passing threshold maximizes calibration automation.
                selected[key] = t
    return curve, selected


def match_threshold(confidence: np.ndarray, count: int) -> float | None:
    """Use only the fit sample. Keep equal confidence together and break ties conservatively."""
    values, freq = np.unique(confidence, return_counts=True)
    counts = np.r_[0, freq[::-1].cumsum()]
    i = int(np.argmin(np.abs(counts - count)))
    if i == 0:
        return None
    return 0.0 if i == len(values) else float(values[-i])


def compare_singletons(fit: Sample, cal: Sample, test: Sample, method: str) -> dict:
    hits = cal.hits()
    y = cal.gold[hits].astype(int)
    cal_scores = cal.scores(method)[hits, y]
    q = conformal_quantile(cal_scores, ALPHA)
    fit_single, _ = fit.singleton(method, q)
    match = match_threshold(fit.confidence, int(fit_single.sum()))
    accept, predicted = test.singleton(method, q)
    return {
        "q": q if np.isfinite(q) else None,
        "full_set_fallback": not np.isfinite(q),
        "calibration_hits": len(y),
        "fit_singletons": int(fit_single.sum()),
        "matched_threshold": match,
        "fit_max_p_acceptances": fit.max_p(match)["accepted"],
        "test_singleton": test.report(accept, predicted),
        "test_matched_max_p": test.max_p(match),
    }


def evaluate(rows: list[dict], dataset: str) -> dict:
    samples = assign(rows, dataset)
    fit, cal, test = (samples[k] for k in SPLITS)
    cal_curve, selected = learn_then_test(cal)
    return {
        "assignment": {k: v.assignment for k, v in samples.items()},
        "calibration_curve": cal_curve,
        "ltt": {
            goal: {
                "threshold": t,
                "status": "passed" if t is not None else "no_passing_threshold",
                "test": test.max_p(t),
            }
            for goal, t in selected.items()
        },
        "test_curve": [{"threshold": t, **test.max_p(t)} for t in GRID],
        "singleton_comparison": {
            method: compare_singletons(fit, cal, test, method) for method in ("lac", "aps")
        },
    }
