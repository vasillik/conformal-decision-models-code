"""Exploratory transfer between retrievers at K=20. Run from the repository root.

Uses the frozen assignments, calibration draws and paired test requests. No model calls.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from cdm.analysis import massive, retrieval
from cdm.conformal.scores import Probs, label_scores
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "shift"
GENERATORS = ("tfidf", "bge")
MODELS = ("clef", "qwen3.8-27b", "glide-27b", "kev-27b", "laya-421m", "karpo-31b")
REPS = 2000
COUNTS = ("n", "retrieved", "covered", "accepted", "wrong_singleton", "accepted_without_gold")
NAMES = (
    "gap",
    "end_gap",
    "coverage_if_retrieved",
    "coverage",
    "automation",
    "selective_risk",
    "wrong_per_input",
    "miss_accepted_per_input",
)


def read(path):
    return json.loads(path.read_text())


def write(name, rows):
    with (OUT / f"{name}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def paired_test(panel):
    ids = panel.test[panel.k[panel.test] == 20].reshape(-1, 2)
    if not (panel.groups["generator"][ids] == GENERATORS).all():
        raise ValueError("unexpected retrieval order")
    if any(panel.rows[a]["base_id"] != panel.rows[b]["base_id"] for a, b in ids):
        raise ValueError("mismatched pair")
    return ids


def resampling(panel, test):
    """Row 0 is observed. Rows 1..2000 share multiplicities across all models and scores."""
    cal = np.ones((REPS + 1, len(panel.cal)), dtype=np.int16)
    ev = np.ones((REPS + 1, len(test)), dtype=np.int16)
    if panel.dataset == "massive":
        # Identical stream and sorted union to cdm.analysis.massive.paired_samples.
        rng = np.random.default_rng([massive.SEED, 3])
        workers, labels = np.unique(
            panel.workers[np.r_[panel.cal, test[:, 0]]], return_inverse=True
        )
        for b in range(1, REPS + 1):
            w = np.bincount(rng.integers(len(workers), size=len(workers)), minlength=len(workers))
            cal[b] = w[labels[: len(panel.cal)]]
            ev[b] = w[labels[len(panel.cal) :]]
    else:
        rng = np.random.default_rng([retrieval.SEED, 2, retrieval.DATASETS.index(panel.dataset)])
        for b in range(1, REPS + 1):
            cal[b] = np.bincount(
                rng.integers(len(panel.cal), size=len(panel.cal)), minlength=len(panel.cal)
            )
            ev[b] = np.bincount(rng.integers(len(test), size=len(test)), minlength=len(test))
    return cal, ev


def quantiles(scores, multiplicity, eligible):
    """90% empirical split CP threshold per draw. Only retrieved calibration labels enter."""
    ids = np.flatnonzero(eligible & np.isfinite(scores))
    if not len(ids):
        return np.full(len(multiplicity), np.inf)
    order = ids[np.argsort(scores[ids])]
    cum = multiplicity[:, order].cumsum(axis=1, dtype=np.int32)
    rank = (9 * (cum[:, -1] + 1) + 9) // 10
    return np.append(scores[order], np.inf)[(cum < rank[:, None]).sum(1)]


def percentile(fit, x):
    """Midrank on the fit empirical CDF, including ties."""
    v = np.sort(fit)
    return (np.searchsorted(v, x, "left") + np.searchsorted(v, x, "right")) / (2 * len(v))


def difficulty(panel, test):
    """Shared audit groups are fixed on fit and use both outputs for each test request."""
    gap = np.array([r["retrieval_scores"][0] - r["retrieval_scores"][1] for r in panel.rows])
    fit = panel.fit[panel.k[panel.fit] == 20].reshape(-1, 2)
    native = panel.groups["K_gap"] == "20/high"
    # Common raw threshold checks scale dependence. A separate paired audit uses
    # a shared mean of two within-retriever percentiles on the original policies.
    common_cut = float(np.median(gap[fit]))

    def combined(ids):
        rank = [percentile(gap[fit[:, j]], gap[ids[:, j]]) for j in (0, 1)]
        return np.mean(rank, axis=0)

    shared_cut = float(np.median(combined(fit)))
    shared = combined(test) > shared_cut
    return native, gap > common_cut, shared, common_cut, shared_cut


def equal_budget(groups, strata, rank, eligible):
    """Use nested hash prefixes per stratum, chosen without outcomes or model identity."""
    keep = np.zeros(len(groups), bool)
    for s in np.unique(strata[eligible]):
        ids = [np.flatnonzero((groups == g) & (strata == s) & eligible) for g in GENERATORS]
        n = min(map(len, ids))
        for idx in ids:
            keep[idx[np.argsort(rank[idx])[:n]]] = True
    return keep


def calibrate(panel, scores, weights, mode, budget, source, high, rank):
    """All source-only policies subset the original assignments, never replacing one."""
    cal = panel.cal
    k = panel.k[cal]
    g = panel.groups["generator"][cal]
    stratified = mode != "pool"
    eligible = (k == 20) if stratified else np.ones(len(cal), bool)
    if budget == "equal_assigned":
        eligible = equal_budget(g, k, rank, eligible)
    elif budget == "equal_hits":
        strata = high[cal].astype(int) if stratified else k
        eligible = equal_budget(g, strata, rank, eligible & np.isfinite(scores[cal]))
    if source != "both":
        eligible &= g == source
    cutoffs = []
    audit = []
    for level in [False, True] if stratified else [None]:
        used = eligible if level is None else eligible & (high[cal] == level)
        q = quantiles(scores[cal], weights, used)
        cutoffs.append(q)
        audit.append(
            dict(
                group="all" if level is None else ("high" if level else "low"),
                retained=int(used.sum()),
                hits=int((used & np.isfinite(scores[cal])).sum()),
                threshold=float(q[0]) if np.isfinite(q[0]) else None,
                full_draws=int(np.isinf(q[1:]).sum()),
            )
        )
    return np.stack([cutoffs[0], cutoffs[-1]]), audit


def events(gold, first, second, q, high):
    """Per test request, broadcast across resampled thresholds. Misses stay wrong at +inf."""
    cutoff = q.T[:, high.astype(int)]
    covered = np.isfinite(gold) & (gold <= cutoff)
    accepted = (first <= cutoff) & (second > cutoff)
    return covered, accepted, accepted & ~covered, accepted & ~np.isfinite(gold)


def count_events(w, found, keep, high, statuses):
    """Low and high sufficient counts on a single retriever by draw."""
    blocks = []
    for stratum in (~high, high):
        m = keep & stratum
        weighted = w * m
        values = [weighted.sum(1), weighted[:, found].sum(1)]
        values += [
            np.einsum("ij,ij->i", weighted, status, dtype=np.result_type(w.dtype, np.int32))
            for status in statuses
        ]
        blocks.append(np.stack(values, axis=1))
    return np.stack(blocks, axis=0)


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(den, np.nan, dtype=float), where=den > 0)


def estimates(counts):
    """Divide *after* mixing low/high, two retrievers, and bootstrap multiplicities."""
    low, high = counts
    n, h, c, a, r, m = (low + high).T
    return np.stack(
        [
            ratio(high[:, 2], high[:, 1]) - ratio(low[:, 2], low[:, 1]),
            ratio(high[:, 2], high[:, 0]) - ratio(low[:, 2], low[:, 0]),
            ratio(c, h),
            ratio(c, n),
            ratio(a, n),
            ratio(r, a),
            ratio(r, n),
            ratio(m, n),
        ],
        axis=1,
    )


def mix(counts, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("invalid TF-IDF traffic share")
    return estimates(fraction * counts[0] + (1 - fraction) * counts[1])


def summarize(estimates_by_draw):
    """Percentile intervals. Each paired contrast is formed before taking percentiles."""
    x = estimates_by_draw
    n = np.isfinite(x[1:]).sum(axis=0)
    ci = np.full((2, x.shape[1]), np.nan)
    if n.any():
        ci[:, n > 0] = np.nanquantile(x[1:, n > 0], [0.025, 0.975], axis=0)
    row = {}
    for i, metric in enumerate(NAMES):
        for suffix, val in zip(("", "_lo", "_hi"), (x[0, i], *ci[:, i]), strict=True):
            row[metric + suffix] = round(float(val), 10) if np.isfinite(val) else None
        row[metric + "_defined"] = int(n[i])
    return row


def verify(panel, report, method, rule, counts, thresholds):
    """Match original thresholds, counts and all published LAC bootstrap contrasts."""
    ref = report["raw"][f"{method}/{rule}"]
    for entry in thresholds:
        name = entry["group"]
        key = name if name == "all" else f"20/{name}"
        r = ref["thresholds"][key]
        assert (r["assigned"], r["retrieved"]) == (entry["retained"], entry["hits"])
        np.testing.assert_allclose(r["threshold"], entry["threshold"], rtol=0, atol=1e-12)
    total = counts[:, :, 0].sum(axis=(0, 1))
    np.testing.assert_array_equal(total, [ref["metrics"]["K20"][key] for key in COUNTS])


def scenarios():
    for rule in ("pool", "K_gap", "common_raw"):
        yield rule, "original", "both"
        for budget in ("original", "equal_assigned", "equal_hits"):
            for source in GENERATORS:
                yield rule, budget, source


def study(panel, report, model, method, scores, weights, output):
    test = paired_test(panel)
    train_w, test_w = weights
    native, raw, shared, raw_cut, shared_cut = difficulty(panel, test)
    rank = np.array(
        [
            hashlib.sha256(("shift-v1:" + panel.rows[i]["base_id"]).encode()).hexdigest()
            for i in panel.cal
        ]
    )
    first, second = np.sort(scores[test], axis=-1)[:, :, :2].transpose(2, 0, 1)
    gold = np.full(len(scores), np.inf)
    present = panel.truth.any(axis=1)
    gold[present] = scores[panel.truth]
    dual = present[test].all(axis=1)
    metadata = dict(dataset=panel.dataset, model=model, score=method)
    paired = {}
    for rule, budget, source in scenarios():
        high = raw if rule == "common_raw" else native
        q, audit = calibrate(panel, gold, train_w, rule, budget, source, high, rank)
        base = dict(**metadata, rule=rule, budget=budget, cal_source=source)
        for row in audit:
            output["thresholds"].append(dict(**base, raw_cut=raw_cut, shared_cut=shared_cut, **row))
        by_scope = {}
        for j, g in enumerate(GENERATORS):
            ids = test[:, j]
            status = events(gold[ids], first[:, j], second[:, j], q, high[ids])
            masks = [("all", np.ones(len(ids), bool), high[ids]), ("both_hit", dual, high[ids])]
            if rule == "K_gap":
                masks.append(("same_group_both_hit", dual, shared))
            for scope, keep, upper in masks:
                block = count_events(test_w, present[ids], keep, upper, status)
                by_scope.setdefault(scope, []).append(block)
                for level, v in zip(("low", "high"), block, strict=True):
                    output["counts"].append(
                        dict(
                            **base,
                            scope=scope,
                            target=g,
                            level=level,
                            **dict(zip(COUNTS, v[0].tolist(), strict=True)),
                        )
                    )
        for scope, pair in by_scope.items():
            counts = np.array(pair)
            line = dict(**base, scope=scope)
            if source == "both":
                if scope == "all" and rule in ("pool", "K_gap"):
                    verify(panel, report, method, rule, counts, audit)
                for pct in range(0, 101, 5):
                    output["mixtures"].append(
                        dict(**line, tfidf_pct=pct, **summarize(mix(counts, pct / 100)))
                    )
                delta = estimates(counts[0]) - estimates(counts[1])
                output["contrasts"].append(dict(**line, **summarize(delta)))
            else:
                paired[rule, budget, scope, source] = [estimates(c) for c in counts]
    for (rule, budget, scope, source), values in paired.items():
        target_index = 1 - GENERATORS.index(source)
        target = GENERATORS[target_index]
        trained = paired[rule, budget, scope, target][target_index]
        shifted = values[target_index]
        for contrast, x in [
            ("source", shifted),
            ("target", trained),
            ("source_minus_target", shifted - trained),
        ]:
            output["transfer"].append(
                dict(
                    **metadata,
                    rule=rule,
                    budget=budget,
                    scope=scope,
                    cal_source=source,
                    target=target,
                    contrast=contrast,
                    **summarize(x),
                )
            )


def panel_data(model, dataset, rows):
    private = RESULTS / "logits"
    if dataset == "massive":
        path = private / model / "massive_v1"
        ref = RESULTS / "massive" / f"{model}.json"
        p = massive.MassivePanel.create(
            massive.load_scored(rows, path, model), massive.load_workers()
        )
        return p, read(ref), [massive.SEED, 1]
    path = private / model
    ref = read(RESULTS / "retrieval" / f"{model}-both.json")[dataset]
    scored = retrieval.load_scored(rows, path / "retrieval_v1", model)
    p = retrieval.Panel.create(scored, dataset, "both")
    return p, ref, [retrieval.SEED, 1, retrieval.DATASETS.index(dataset)]


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    OUT.mkdir(parents=True, exist_ok=True)
    output = {key: [] for key in ["counts", "thresholds", "mixtures", "contrasts", "transfer"]}
    for dataset in ("massive", *retrieval.DATASETS):
        stem = "massive" if dataset == "massive" else "retrieval"
        rows = list(read_rows(ROOT / f"artifacts/lists/{stem}_v1.jsonl.gz"))
        weights = None
        for model in MODELS:
            print(dataset, model, flush=True)
            panel, ref, seed = panel_data(model, dataset, rows)
            if weights is None:
                weights = resampling(panel, paired_test(panel))
            design = panel.design()
            for field in ("cal_ids_sha256", "gap_medians", "test_requests"):
                assert design[field] == ref["design"][field]
            probs = Probs.from_logits([r["logits"] for r in panel.rows])
            differences = []
            for method in ("lac", "aps"):
                scores = label_scores(method, probs, np.random.default_rng(seed))
                study(panel, ref, model, method, scores, weights, output)
                if method == "lac":
                    for rule in ("pool", "K_gap"):
                        rr = next(
                            r
                            for r in reversed(output["mixtures"])
                            if r["tfidf_pct"] == 50 and r["scope"] == "all" and r["rule"] == rule
                        )
                        differences.append(rr)
            if dataset != "massive":
                for metric in ("coverage", "coverage_if_retrieved", "automation", "selective_risk"):
                    delta = differences[1][metric] - differences[0][metric]
                    np.testing.assert_allclose(
                        delta, ref["K20_gap_minus_pool"][metric]["estimate"], atol=1e-9, rtol=0
                    )
            del panel, probs
        for name, records in output.items():
            write(name, records)


if __name__ == "__main__":
    main()
