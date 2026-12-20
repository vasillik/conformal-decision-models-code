"""Exploratory paired set-size and coverage audit of two archived retrieval protocols.

Run from repository root with .venv/bin/python experiments/set_calibration.py.
The test records are the same six lists per query for every model. Only the
originally assigned calibration rows whose answer was retrieved contribute.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

# Bound resource usage for the stand-alone job without changing a test process.
if __name__ == "__main__":
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )

import numpy as np
import pyarrow as pa

from cdm.analysis import massive, retrieval
from cdm.conformal.calibrate import conformal_quantile, prediction_sets
from cdm.conformal.scores import Probs, aps_scores, lac_scores
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sets"
MODELS = ("clef", "qwen3.8-27b", "glide-27b", "kev-27b", "laya-421m", "karpo-31b")
CORPORA = ("massive", "clinc150", "banking77")
RULES = ("pool", "K", "joint", "K_gap", "joint_gap", "K_random", "joint_random", "K_fake_retriever")
# Angelopoulos et al. (2021), Eq. 4 and Table 3. Preserve the leading rank.
REGULARIZATION = 0.01
K_REG = 1
SHUFFLE_SEED = 20261223
REPS = 2000
PLACEBOS = 50


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources(name, model):
    root = ROOT / "results"
    path = root / "logits" / model / f"{name}_v1"
    ref = root / name / (f"{model}.json" if name == "massive" else f"{model}-both.json")
    files = {p.name: file_hash(p) for p in path.glob("shard_*.parquet")}
    if not files or files != read(path / "verified.json"):
        raise ValueError(f"{path}: wrong shard hashes")
    reference = read(ref)
    run = read(path / "run.json")
    if run["input_sha256"] != reference["input_sha256"] or reference["model"] != model:
        raise ValueError("model or inputs differ from frozen analysis")
    return (
        path,
        reference,
        dict(
            model=model,
            panel=name,
            checkpoint=run["hf_revision"],
            input_sha256=run["input_sha256"],
            archive_sha256=file_hash(path / "verified.json"),
            baseline_sha256=file_hash(ref),
            shards=len(files),
        ),
    )


def score_matrices(p, seed, penalty=REGULARIZATION, k_reg=K_REG):
    """Common U and tie order for randomized APS and RAPS. One-based ranks."""
    rng = np.random.default_rng(seed)
    u, ties = rng.uniform(size=p.n), rng.uniform(size=p.p.shape)
    aps = aps_scores(p, u, ties)
    order = np.lexsort((ties, -np.where(p.mask, p.p, -1.0)), axis=1)
    ranks = order.argsort(axis=1) + 1
    raps = aps + penalty * np.maximum(0, ranks - k_reg)
    return {"lac": lac_scores(p), "aps": aps, "raps": raps}


def controls(panel, rep):
    """Permute gap and retriever labels without seeing scores or hit flags.

    Test gap pairs travel together across all K. Calibration has one random
    list per request so we shuffle inside the original parent cells instead.
    """
    g = panel.groups["generator"]
    high = np.char.endswith(panel.groups["K_gap"], "/high")
    gen = g == "bge"
    fake_gap = high.copy()
    fake_gen = gen.copy()
    rng = np.random.default_rng([SHUFFLE_SEED, CORPORA.index(panel.dataset), rep])
    for key in np.unique(panel.groups["joint"][panel.cal]):
        idx = panel.cal[panel.groups["joint"][panel.cal] == key]
        fake_gap[idx] = rng.permutation(high[idx])
    for k in (5, 10, 20):
        idx = panel.cal[panel.k[panel.cal] == k]
        fake_gen[idx] = rng.permutation(gen[idx])
    test = panel.test.reshape(-1, 6)
    fake_gap[test] = high[rng.permutation(test, axis=0)]
    fake_gen[test] = gen[test] ^ rng.integers(2, size=(len(test), 1), dtype=bool)
    k = panel.groups["K"]
    return {
        "K_random": np.char.add(k, np.where(fake_gap, "/high", "/low")),
        "joint_random": np.char.add(panel.groups["joint"], np.where(fake_gap, "/high", "/low")),
        "K_fake_retriever": np.char.add(k, np.where(fake_gen, "/bge", "/tfidf")),
    }


def bootstrap_weights(panel, n_boot):
    """Weights over original cal requests and K=20 test pairs, matching archived streams."""
    cal = panel.cal
    test = panel.test[panel.k[panel.test] == 20].reshape(-1, 2)
    a = np.ones((len(cal), n_boot + 1), dtype=np.int16)
    b = np.ones((len(test), n_boot + 1), dtype=np.int16)
    if panel.dataset == "massive":
        rng = np.random.default_rng([massive.SEED, 3])
        unique, inv = np.unique(panel.workers[np.r_[cal, test[:, 0]]], return_inverse=True)
        for rep in range(1, n_boot + 1):
            weights = np.bincount(
                rng.integers(len(unique), size=len(unique)), minlength=len(unique)
            )
            w = weights[inv]
            a[:, rep], b[:, rep] = w[: len(cal)], w[len(cal) :]
    else:
        rng = np.random.default_rng([retrieval.SEED, 2, retrieval.DATASETS.index(panel.dataset)])
        for rep in range(1, n_boot + 1):
            for dest in (a, b):
                n = len(dest)
                dest[:, rep] = np.bincount(rng.integers(n, size=n), minlength=n)
    return a, b


def weighted_threshold(values, weights):
    """Exact finite-sample quantile for integer bootstrap multiplicities, per column."""
    order = np.argsort(values)
    freq = np.cumsum(weights[order], axis=0, dtype=np.int32)
    if not len(freq):
        return np.full(weights.shape[1], np.inf)
    rank = (9 * (freq[-1] + 1) + 9) // 10
    q = values[order[(freq >= rank).argmax(axis=0)]]
    return np.where(rank <= freq[-1], q, np.inf)


def bounds(x):
    valid = x[np.isfinite(x)]
    return dict(
        defined=len(valid),
        lo95=np.quantile(valid, 0.025) if len(valid) else None,
        hi95=np.quantile(valid, 0.975) if len(valid) else None,
    )


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def estimates(counts):
    """Shape [retriever, gap, count, replicate]. Count order follows count_events."""
    n, h, c, s, w, e, f, size, absent = counts.sum(axis=(0, 1))
    by = ratio(counts[:, :, 2], counts[:, :, 1])
    d = by[:, 1] - by[:, 0]
    level = ratio(counts[:, :, 2].sum(0), counts[:, :, 1].sum(0))
    return dict(
        coverage=ratio(c, n),
        coverage_if_retrieved=ratio(c, h),
        automation=ratio(s, n),
        selective_risk=ratio(w, s),
        wrong_per_1000=1000 * ratio(w, n),
        wrong_missing_per_1000=1000 * ratio(absent, n),
        empty_rate=ratio(e, n),
        full_rate=ratio(f, n),
        mean_size=ratio(size, n),
        D=level[1] - level[0],
        D_tfidf=d[0],
        D_bge=d[1],
        D_difference=d[0] - d[1],
        max_abs_D=np.max(np.abs(d), axis=0),
        min_cell=np.min(by, axis=(0, 1)),
    )


def count_events(scores, gold, found, q, weights):
    """Evaluate every test weight column at its own cutoff without a 3-D score tensor."""
    # All lists here have exactly 20 options. The score matrices include no padding.
    # Cache widths at distinct cutoffs using the first cutoff that includes each label.
    thresholds, index = np.unique(q, return_inverse=True)
    offsets = np.searchsorted(thresholds, scores, side="left")
    width = np.zeros((len(scores), len(thresholds) + 1), dtype=np.uint8)
    np.add.at(width, (np.arange(len(scores))[:, None], offsets), 1)
    width = np.cumsum(width, axis=1, dtype=np.uint8)[:, index]
    hit = (gold[:, None] <= q) & found[:, None]
    single = width == 1

    def total(flag):
        return np.einsum("ij,ij->j", weights, flag, dtype=np.int32)

    return np.array(
        [
            weights.sum(axis=0),
            weights[found].sum(axis=0),
            total(hit),
            total(single),
            total(single & ~hit),
            total(width == 0),
            total(width == 20),
            total(width),
            total(single & ~found[:, None]),
        ]
    )


def resample(panel, scores, codes, weights):
    a, b = weights
    cal = panel.cal
    test = panel.test[panel.k[panel.test] == 20]
    high = panel.groups["K_gap"][test] == "20/high"
    gen = panel.groups["generator"][test] == "bge"
    present = panel.truth.any(axis=1)
    gold = np.full(len(scores), np.inf)
    gold[present] = scores[panel.truth]
    strata = codes[test]
    bins = codes[cal]
    counts = np.zeros((2, 2, 9, b.shape[1]), dtype=np.int64)
    cuts = {}
    for label in np.unique(np.r_[bins, strata]):
        use = (bins == label) & present[cal]
        q = weighted_threshold(gold[cal[use]], a[use])
        cuts[str(label)] = q
        for g in (0, 1):
            for h in (0, 1):
                idx = np.flatnonzero((gen == g) & (high == h) & (strata == label))
                if len(idx):
                    rows = test[idx]
                    counts[g, h] += count_events(
                        scores[rows], gold[rows], present[rows], q, b[idx // 2]
                    )
    return estimates(counts), cuts


def placebo_points(panel, scores, codes):
    """Test K20 only. Refit the full rule on the original assigned calibration sample."""
    test = panel.test[panel.k[panel.test] == 20]
    found = panel.truth.any(axis=1)
    use = panel.cal[found[panel.cal]]
    y = scores[use][panel.truth[use]]
    thresholds = np.empty(len(test))
    bins = codes[use]
    for label in np.unique(codes[test]):
        thresholds[codes[test] == label] = conformal_quantile(y[bins == label], 0.1)
    sets = scores[test] <= thresholds[:, None]
    size = sets.sum(axis=1)
    hit = (sets & panel.truth[test]).any(axis=1)
    gen = panel.groups["generator"][test] == "bge"
    gap = panel.groups["K_gap"][test] == "20/high"
    counts = np.empty((2, 2, 9, 1), dtype=np.int64)
    for g in (0, 1):
        for h in (0, 1):
            m = (gen == g) & (gap == h)
            one = m & (size == 1)
            counts[g, h, :, 0] = [
                m.sum(),
                found[test[m]].sum(),
                hit[m].sum(),
                one.sum(),
                (one & ~hit).sum(),
                (m & (size == 0)).sum(),
                (m & (size == 20)).sum(),
                size[m].sum(),
                (one & ~found[test]).sum(),
            ]
    return {k: v[0] for k, v in estimates(counts).items()}


def same(a, b):
    if b is None:
        if np.isfinite(a):
            raise ValueError("undefined rate expected")
    else:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def check_anchor(dataset, ref, trial, n_boot):
    """Exact checks against previous 2,000-replicate cluster or paired request intervals."""
    if n_boot != REPS:
        return
    if dataset == "massive":
        table = ref["K20"]["worker"]
        pairs = [
            (trial["lac", name]["D"], table[name]["high_minus_low_if_retrieved"])
            for name in ("pool", "K_gap")
        ]
    else:
        pairs = [
            (trial["lac", "K_gap"][metric] - trial["lac", "pool"][metric], prev)
            for metric, prev in ref["K20_gap_minus_pool"].items()
            if metric != "replicates"
        ]
    for x, prev in pairs:
        ci = bounds(x[1:])
        same(x[0], prev["estimate"])
        same([ci["lo95"], ci["hi95"]], prev["ci95"])
        same(ci["defined"], prev["defined"])


def analyze(panel, ref, model, weights, output, n_random):
    corpus = panel.dataset
    seed = (
        [massive.SEED, 1]
        if corpus == "massive"
        else [retrieval.SEED, 1, retrieval.DATASETS.index(corpus)]
    )
    p = Probs.from_logits([r["logits"] for r in panel.rows])
    methods = score_matrices(p, seed)
    data = {"dataset": corpus, "model": model}
    design = panel.design()
    if any(
        design[k] != ref["design"][k]
        for k in ("cal_ids_sha256", "cal_requests", "cal_retrieved", "test_requests", "gap_medians")
    ):
        raise ValueError("assignment mismatch")
    old_slices = panel.test_slices()
    panel.groups["joint_gap"] = np.char.add(
        panel.groups["joint"],
        np.where(np.char.endswith(panel.groups["K_gap"], "/high"), "/high", "/low"),
    )
    panel.groups.update(controls(panel, 0))
    slices = dict(old_slices)
    for label in np.unique(panel.groups["joint_gap"][panel.test]):
        slices["K" + label] = np.flatnonzero(panel.groups["joint_gap"][panel.test] == label)
    trial = {}
    for method, scores in methods.items():
        for rule in RULES:
            tag = {**data, "method": method, "rule": rule}
            table, cut = panel.calibrate(scores, rule)
            sets = prediction_sets(scores[panel.test], p.mask[panel.test], cut)
            metrics = panel.summary(sets, slices)
            if method != "raps" and rule in ("pool", "K", "joint", "K_gap"):
                old = ref["raw"][f"{method}/{rule}"]
                for key in old_slices:
                    if metrics[key] != old["metrics"][key]:
                        raise ValueError(f"baseline mismatch {tag} {key}")
                if table != old["thresholds"]:
                    raise ValueError("threshold mismatch")
            for key, vals in metrics.items():
                vals.update(
                    empty_rate=vals["empty"] / vals["n"],
                    full_rate=vals["full"] / vals["n"],
                    wrong_per_1000=1000 * vals["wrong_singleton"] / vals["n"],
                    wrong_missing_per_1000=1000 * vals["accepted_without_gold"] / vals["n"],
                )
                output["metrics"].append({**tag, "slice": key, **vals})
            estimates_by_key, qs = resample(panel, scores, panel.groups[rule], weights)
            trial[method, rule] = estimates_by_key
            for key in estimates_by_key.keys() & metrics["K20"].keys():
                same(estimates_by_key[key][0], metrics["K20"][key])
            for name, q in qs.items():
                vals = table[name]
                same(q[0], vals["threshold"])
                mask = panel.groups[rule][panel.test] == name
                finite = q[1:][np.isfinite(q[1:])]
                output["thresholds"].append(
                    {
                        **tag,
                        "cell": name,
                        **vals,
                        "test_n": int(mask.sum()),
                        "test_retrieved": int(panel.truth[panel.test[mask]].sum()),
                        "test_full": int(
                            (sets[mask].sum(axis=1) == panel.k[panel.test[mask]]).sum()
                        ),
                        "test_mean_size": sets[mask].sum(axis=1).mean() if mask.any() else None,
                        "bootstrap_infinite": int(np.isinf(q[1:]).sum()),
                        "bootstrap_sd": float(finite.std(ddof=1)) if len(finite) > 1 else None,
                        **bounds(q[1:]),
                    }
                )
    check_anchor(corpus, ref, trial, weights[0].shape[1] - 1)
    for (method, rule), values in trial.items():
        comparators = [None]
        if rule != "pool":
            comparators.append((method, "pool"))
        if rule == "joint_gap":
            comparators.extend([(method, "K_gap"), (method, "joint"), (method, "joint_random")])
        if rule == "K_gap":
            comparators.extend([(method, "K"), (method, "K_random")])
        if rule == "joint":
            comparators.extend([(method, "K"), (method, "K_fake_retriever")])
        if method != "lac":
            comparators.append(("lac", rule))
        if method == "raps":
            comparators.append(("aps", rule))
        for ref_key in comparators:
            for endpoint, x in values.items():
                z = x if ref_key is None else x - trial[ref_key][endpoint]
                output["intervals"].append(
                    {
                        **data,
                        "method": method,
                        "rule": rule,
                        "minus": "/".join(ref_key) if ref_key else "",
                        "slice": "K20",
                        "metric": endpoint,
                        "estimate": z[0],
                        **bounds(z[1:]),
                    }
                )
    for rep in range(n_random):
        for rule, codes in controls(panel, rep).items():
            for method, scores in methods.items():
                point = placebo_points(panel, scores, codes)
                if rep == 0:
                    for k, v in point.items():
                        same(v, trial[method, rule][k][0])
                output["placebo"].append(
                    {**data, "method": method, "rule": rule, "draw": rep, **point}
                )


def clean(x):
    if isinstance(x, list):
        return ",".join(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--n-boot", type=int, default=REPS)
    parser.add_argument("--n-random", type=int, default=PLACEBOS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--corpora", nargs="+", choices=CORPORA, default=CORPORA)
    args = parser.parse_args()
    if min(args.n_boot, args.n_random) <= 0:
        parser.error("positive repeat counts required")
    if len(set(args.models)) != len(args.models) or len(set(args.corpora)) != len(args.corpora):
        parser.error("specify each model and corpus once")
    if args.out_dir.resolve() == OUT.resolve() and (
        args.n_boot != REPS
        or args.n_random != PLACEBOS
        or tuple(args.models) != MODELS
        or tuple(args.corpora) != CORPORA
    ):
        parser.error("use an alternate directory for partial analyses")
    out = args.out_dir
    output = {k: [] for k in ("metrics", "intervals", "thresholds", "placebo")}
    audit = {
        "exploratory": True,
        "script_sha256": file_hash(Path(__file__)),
        "numpy": np.__version__,
        "bootstrap_unit": {"massive": "worker", "clinc150": "request", "banking77": "request"},
        "rule_order": RULES,
        "interval_slice": "K20",
        "alpha": 0.1,
        "temperature": 1,
        "bootstrap": args.n_boot,
        "random_partitions": args.n_random,
        "shuffle_seed": SHUFFLE_SEED,
        "k_reg": K_REG,
        "lambda": REGULARIZATION,
        "sources": [],
        "assignments": {},
    }
    t0 = time.monotonic()
    for corpus in args.corpora:
        is_massive = corpus == "massive"
        name = "massive" if is_massive else "retrieval"
        rows = list(read_rows(ROOT / f"artifacts/lists/{name}_v1.jsonl.gz"))
        mod = massive if is_massive else retrieval
        workers = massive.load_workers() if is_massive else None
        weights = None
        for model in args.models:
            path, ref, meta = sources(name, model)
            scored = mod.load_scored(rows, path, model)
            panel = (
                massive.MassivePanel.create(scored, workers)
                if is_massive
                else retrieval.Panel.create(scored, corpus)
            )
            audit["sources"].append({**meta, "dataset": corpus})
            if weights is None:
                weights = bootstrap_weights(panel, args.n_boot)
                design = panel.design()
                audit["assignments"][corpus] = {
                    k: v for k, v in design.items() if k not in ("cal_assignment", "test_lists")
                }
            analyze(
                panel, ref if is_massive else ref[corpus], model, weights, output, args.n_random
            )
            print(f"{corpus} {model} verified, elapsed {time.monotonic() - t0:.1f}s", flush=True)
            del panel, scored
        del rows
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in output.items():
        with (out / f"{name}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: clean(v) for k, v in row.items()} for row in rows)
    audit["outputs"] = {
        k: dict(records=len(v), sha256=file_hash(out / f"{k}.csv")) for k, v in output.items()
    }
    (out / "manifest.json").write_text(json.dumps(audit, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
