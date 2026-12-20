"""Compare Laya on full catalogs and short lists using paired bootstrap draws."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )

import numpy as np
from scipy.special import log_softmax

import build_catalog as panel
from build_catalog import COUNTS, KS
from cdm.analysis.massive import load_workers
from cdm.analysis.retrieval import metrics
from cdm.conformal.scores import Probs, aps_scores, lac_scores
from cdm.infer.torch_runner import load_logits
from cdm.models.request import read_rows
from set_calibration import bounds, ratio, weighted_threshold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/full_catalog"
MODEL = "laya-421m"
CORPORA = ("massive", "clinc150", "banking77")
SEED = 20261230
REPS = 2000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def score_digest(by_id):
    """Fingerprint the actual rows, in indexed order, including all score values."""
    h = hashlib.sha256()
    for uid in sorted(by_id):
        h.update(uid.encode() + b"\0")
        h.update(np.asarray(by_id[uid], dtype="<f8").tobytes())
    return h.hexdigest()


def weights(cal, test, dataset, workers, reps):
    """Common integer multiplicity per base ID. Column 0 is the point estimate."""
    a = np.ones((len(cal), reps + 1), dtype=np.int16)
    b = np.ones((len(test), reps + 1), dtype=np.int16)
    if dataset == "massive":
        rng = np.random.default_rng([20261222, 3])
        unique, inv = np.unique([workers[x] for x in (*cal, *test)], return_inverse=True)
        for rep in range(1, reps + 1):
            freq = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
            w = freq[inv]
            a[:, rep], b[:, rep] = w[: len(cal)], w[len(cal) :]
    else:
        rng = np.random.default_rng([20261220, 2, ("clinc150", "banking77").index(dataset)])
        for rep in range(1, reps + 1):
            for dest in (a, b):
                n = len(dest)
                dest[:, rep] = np.bincount(rng.integers(n, size=n), minlength=n)
    return a, b


@dataclass
class Design:
    dataset: str
    cal: tuple
    test: tuple
    position: dict
    labels: dict
    noise: np.ndarray
    weights: tuple

    @classmethod
    def create(cls, dataset, rows, workers, reps):
        cal, test = [
            tuple(sorted(r["base_id"] for r in rows if r["split"] == part))
            for part in ("cal", "test")
        ]
        require(len(set(cal + test)) == len(cal) + len(test), "duplicated base ID")
        require(
            (len(cal), len(test)) == (COUNTS[dataset]["cal"], COUNTS[dataset]["test"]),
            "unexpected cal/test counts",
        )
        labels = sorted({x.removeprefix(dataset + ":") for x in rows[0]["options"]})
        require(len(labels) == KS[dataset], "incorrect full inventory")
        # A common U per request and a common tie key per request-label pair.
        rng = np.random.default_rng([SEED, CORPORA.index(dataset)])
        noise = rng.random((len(cal) + len(test), len(labels) + 1))
        return cls(
            dataset,
            cal,
            test,
            {s: i for i, s in enumerate(cal + test)},
            {s: i + 1 for i, s in enumerate(labels)},
            noise,
            weights(cal, test, dataset, workers, reps),
        )

    def randomization(self, rows, width):
        row_id = np.array([self.position[r["base_id"]] for r in rows])
        indices = np.zeros((len(rows), width), dtype=int)
        for i, r in enumerate(rows):
            indices[i, : r["K"]] = [
                self.labels[s.removeprefix(self.dataset + ":")] for s in r["options"]
            ]
        return self.noise[row_id, 0], self.noise[row_id[:, None], indices]


def scores(p, u, ties):
    """Ordered top1 tie convention of the pilot. Only APS and RAPS share random tie keys."""
    order = np.lexsort((ties, -np.where(p.mask, p.p, -1.0)), axis=1)
    aps = aps_scores(p, u, ties)
    top = np.arange(p.p.shape[1]) == p.p.argmax(axis=1)[:, None]
    return {
        "top1": np.where(top, 0.0, np.inf),
        "lac": lac_scores(p),
        "aps": aps,
        "raps": aps + 0.01 * order.argsort(axis=1),
    }


def sample_metrics(values, y, found, q, w):
    """Uniform test K. Evaluate every resampled threshold without a 3D option tensor."""
    k = values.shape[1]
    require(k <= 255 and k > 1, "unexpected list width")
    # Place each option in the first eligible cutoff bin. Tied labels enter together.
    unique, index = np.unique(q, return_inverse=True)
    offsets = np.searchsorted(unique, values, side="left")
    hist = np.zeros((len(values), len(unique) + 1), dtype=np.uint8)
    np.add.at(hist, (np.arange(len(values))[:, None], offsets), 1)
    width = np.cumsum(hist, axis=1, dtype=np.uint8)[:, index]
    hit = found[:, None] & (values[np.arange(len(y)), y, None] <= q)
    single = width == 1

    def total(flag):
        return np.einsum("ij,ij->j", w, flag, dtype=np.promote_types(w.dtype, np.int32))

    n = w.sum(0)
    present = w[found].sum(0)
    covered = total(hit)
    wrong = total(single & ~hit)
    accepted = total(single)
    return dict(
        recall=ratio(present, n),
        coverage=ratio(covered, n),
        coverage_if_retrieved=ratio(covered, present),
        mean_size=ratio(total(width), n),
        relative_size=ratio(total(width), n * k),
        empty_rate=ratio(total(width == 0), n),
        full_rate=ratio(total(width == k), n),
        automation=ratio(accepted, n),
        selective_risk=ratio(wrong, accepted),
        wrong_per_1000=1000 * ratio(wrong, n),
        wrong_missing_per_1000=1000 * ratio(total(single & ~found[:, None]), n),
    )


def select_indices(rows, base_order):
    indices = sorted(rows, key=lambda i: rows[i])
    require(tuple(rows[i] for i in indices) == base_order, "budget or paired base IDs differ")
    return np.array(indices, dtype=int)


def indices(data, ids, part, cell=None, assigned=False):
    return select_indices(
        {
            i: r["base_id"]
            for i, r in enumerate(data)
            if r["split"] == part
            and (cell is None or (r["composition"], r["K"]) == cell)
            and (not assigned or r["assigned_cal"])
        },
        ids,
    )


def add_intervals(out, tag, trial, minus, reference=None):
    for name, value in trial.items():
        delta = value if reference is None else value - reference[name]
        out.append(
            {**tag, "minus": minus, "metric": name, "estimate": delta[0], **bounds(delta[1:])}
        )


@dataclass
class Events:
    """One indicator per test request, coupled across arms and bootstrap draws."""

    estimates: dict
    found: np.ndarray | None
    covered: np.ndarray | None


def decompose(small, large, weights):
    """Use the same denominators when separating extra retrieval and retained hits."""
    require(not np.any(small.found & ~large.found), "non-nested retrieval support")
    require(
        not np.any(small.covered[~small.found]) and not np.any(large.covered[~large.found]),
        "missing label counted as covered",
    )
    new = large.found & ~small.found
    gained = small.found[:, None] & ~small.covered & large.covered
    lost = small.covered & ~large.covered
    new_covered = new[:, None] & large.covered

    def total(flag):
        return np.einsum("ij,ij->j", weights, flag, dtype=np.promote_types(weights.dtype, np.int32))

    n = weights.sum(0)
    shared = weights[small.found].sum(0)
    added = weights[new].sum(0)
    extension = total(new_covered)
    gain = total(gained)
    loss = total(lost)
    require(
        np.array_equal(extension + gain - loss, total(large.covered) - total(small.covered)),
        "coverage decomposition does not balance",
    )
    result = dict(
        n=int(n[0]),
        shared_hits=int(shared[0]),
        new_hits=int(added[0]),
        covered_small=int(small.covered[:, 0].sum()),
        covered_large=int(large.covered[:, 0].sum()),
        covered_new=int(extension[0]),
        gained_shared=int(gain[0]),
        lost_shared=int(loss[0]),
    )
    series = dict(
        delta=ratio(extension + gain - loss, n),
        added_contribution=ratio(extension, n),
        shared_contribution=ratio(gain - loss, n),
        delta_on_shared=ratio(gain - loss, shared),
        coverage_on_new=ratio(extension, added),
    )
    np.testing.assert_allclose(
        series["delta"],
        large.estimates["coverage"] - small.estimates["coverage"],
        atol=1e-12,
        rtol=0,
    )
    for name, value in series.items():
        result[name] = value[0]
        result.update({name + "_" + key: v for key, v in bounds(value[1:]).items()})
    return result


def evaluate(data, logits, design, tag, out, reference=None):
    """One threshold per arm. A second analysis conditions on each development cell."""
    rows = [r for r in data if r["split"] in ("cal", "test")]
    require(len({r["item_id"] for r in rows}) == len(rows), "duplicate item ID")
    z = [np.asarray(logits[r["item_id"]], float) for r in rows]
    require(
        all(v.shape == (r["K"],) and np.isfinite(v).all() for v, r in zip(z, rows, strict=True)),
        "misaligned or nonfinite vector",
    )
    p = Probs.from_logits(z)
    matrices = scores(p, *design.randomization(rows, p.p.shape[1]))
    padded = np.full_like(p.p, -np.inf)
    padded[p.mask] = np.concatenate(z)
    stable = -log_softmax(padded, axis=1)
    found = np.array([r["gold"] in r["options"] for r in rows])
    y = np.array(
        [r["options"].index(r["gold"]) if ok else 0 for r, ok in zip(rows, found, strict=True)]
    )
    for r, ok, j in zip(rows, found, y, strict=True):
        require(r["gold_idx"] == (j if ok else None), "incorrect nullable gold")
    full = tag["arm"] == "full"
    if full or tag["arm"] == "controlled":
        require(found.all(), "missing expected label")
    a, b = design.weights
    pooled = indices(rows, design.cal, "cal", assigned=True)
    cells = sorted({(r["composition"], r["K"]) for r in rows if r["split"] == "test"})
    expected = (
        [("full", KS[design.dataset])]
        if full
        else [
            (g, k)
            for g in (("bge", "tfidf") if tag["arm"] == "retrieval" else ("confusable", "random"))
            for k in (5, 10, 20)
        ]
    )
    require(cells == expected, "incorrect test cells")
    results = {}
    comparisons = {}
    first = {}
    for cell in cells:
        test = indices(rows, design.test, "test", cell)
        k = cell[1]
        truth = (np.arange(k) == y[test, None]) & found[test, None]
        schemes = {"pooled": pooled}
        if not full and design.dataset != "massive":
            schemes["specific"] = indices(rows, design.cal, "cal", cell)
        common = {}
        for scheme, cal in schemes.items():
            present = found[cal]
            use = cal[present]
            for method, matrix in matrices.items():
                if method == "top1" and scheme == "specific":
                    continue
                label = {**tag, "generator": cell[0], "K": k, "scheme": scheme, "method": method}
                top = method == "top1"
                q = (
                    np.zeros(a.shape[1])
                    if top
                    else weighted_threshold(matrix[use, y[use]], a[present])
                )
                values = matrix[test, :k]
                point = values <= q[0]
                observed = metrics(truth, point, np.full(len(test), k))
                observed.update(
                    empty_rate=observed["empty"] / len(test),
                    full_rate=observed["full"] / len(test),
                    wrong_per_1000=1000 * observed["wrong_singleton"] / len(test),
                    wrong_missing_per_1000=1000 * observed["accepted_without_gold"] / len(test),
                )
                trial = sample_metrics(values, y[test], found[test], q, b)
                for key, vals in trial.items():
                    x = observed[key]
                    if not (
                        x is None
                        and np.isnan(vals[0])
                        or x is not None
                        and abs(x - vals[0]) < 1e-10
                    ):
                        raise ValueError(f"{label} {key} mismatch")
                changed = None
                if method == "lac":
                    stable_q = weighted_threshold(stable[use, y[use]], a[present, :1])[0]
                    changed = int(np.any(point != (stable[test, :k] <= stable_q), axis=1).sum())
                out["metrics"].append(
                    {
                        **label,
                        "cal_assigned": 0 if top else len(cal),
                        "cal_retrieved": 0 if top else len(use),
                        "cal_items_sha256": None
                        if top
                        else digest([rows[i]["item_id"] for i in cal]),
                        "threshold": None if top else q[0],
                        "infinite": bool(np.isinf(q[0])),
                        "bootstrap_infinite": int(np.isinf(q[1:]).sum()),
                        "stable_lac_sets_changed": changed,
                        **observed,
                    }
                )
                add_intervals(out["intervals"], label, trial, "")
                if not top:
                    add_intervals(out["intervals"], label, {"threshold": q}, "")
                if scheme == "pooled":
                    common[method] = trial
                else:
                    add_intervals(out["intervals"], label, trial, "pooled", common[method])
                if not full:
                    comparisons[cell, scheme, method] = trial
                    if k == 20:
                        add_intervals(
                            out["intervals"],
                            label,
                            trial,
                            "K5",
                            comparisons[(cell[0], 5), scheme, method],
                        )
                    if cell[0] in ("tfidf", "random"):
                        other = "bge" if cell[0] == "tfidf" else "confusable"
                        add_intervals(
                            out["intervals"],
                            label,
                            trial,
                            other,
                            comparisons[(other, k), scheme, method],
                        )
                if not top:
                    visible = found[test]
                    covered = visible[:, None] & (values[np.arange(len(test)), y[test], None] <= q)
                    events = Events(trial, visible, covered)
                    if full:
                        results[method] = events
                    else:
                        identity = (cell[0], scheme, method)
                        if k == 5:
                            first[identity] = events
                        elif k == 20:
                            out["decomposition"].append(
                                {
                                    **label,
                                    "K": 5,
                                    "larger": "K20",
                                    **decompose(first[identity], events, b),
                                }
                            )
                        if reference is not None:
                            out["decomposition"].append(
                                {
                                    **label,
                                    "larger": "full",
                                    **decompose(events, reference[method], b),
                                }
                            )
                elif full:
                    results[method] = Events(trial, None, None)
                if reference is not None:
                    add_intervals(
                        out["intervals"], label, trial, "full", reference[method].estimates
                    )
    return results


def clean(x):
    if isinstance(x, list):
        return ",".join(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def save(out, meta, directory):
    directory.mkdir(exist_ok=True, parents=True)
    meta["outputs"] = {}
    for name, rows in out.items():
        if not rows:
            raise ValueError(f"empty {name} table")
        file = directory / f"{name}.csv"
        with file.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: clean(v) for k, v in row.items()} for row in rows)
        meta["outputs"][name] = {
            "n": len(rows),
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        }
    (directory / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


CAL_HASH = {
    "controlled": {
        "clinc150": "28f6013bcabf58a7ed2352d8f746e1494f4ead919219b50412b20df544d918c3",
        "banking77": "35710193b7cb0a225790ff70d2f9904e8ecc41502bd1387b21e79d9294ee17d1",
    },
    "retrieval": {
        "clinc150": "7293cca869decf35869c7d1536772d482da524904fa38ee8d092d1f0de00f55c",
        "banking77": "b0500f2df8ef3cb81ad74854baee52248d17fd445b0570a4b9558d4361f15176",
        "massive": "8bbd5967d9105c5ebff3caca46defc0c6a80d34d9278385d2d6a6db256da0821",
    },
}


def assign(rows, ds, arm):
    """Match the original one-per-calibration-request assignment before inspecting hits."""
    cal = [r for r in rows if r["split"] == "cal"]
    if arm == "full" or ds == "massive":
        chosen = cal
    else:
        rng = np.random.default_rng(
            [20261219, 200, 0]
            if arm == "controlled"
            else [20261220, 0, ("clinc150", "banking77").index(ds)]
        )
        require(len(cal) % 6 == 0, f"{ds}: incomplete calibration panel")
        choice = rng.integers(6, size=len(cal) // 6)
        chosen = [cal[6 * i + k] for i, k in enumerate(choice)]
    ids = [r["item_id"] for r in chosen]
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if arm != "full":
        require(CAL_HASH[arm][ds] == digest, f"{ds}/{arm}: changed calibration assignment")
    require(
        len(chosen) == len({r["base_id"] for r in chosen}) == panel.COUNTS[ds]["cal"],
        f"{ds}/{arm}: missing or duplicate assigned requests",
    )
    selected = set(ids)
    for r in rows:
        r["assigned_cal"] = r["item_id"] in selected


def aligned(r, ref):
    ds = ref["dataset"]
    opts = r["options"]
    gold = r["gold"]
    idx = opts.index(gold) if gold in opts else None
    split = "excluded" if r["base_id"] == "banking77:test:1461" else r["split"]
    require(
        ref["text"] == r["text"]
        and ref["split"] == split
        and ref["base_id"] == r["base_id"]
        and ref["gold"] == ds + ":" + gold.removeprefix(ds + ":")
        and len(set(opts)) == len(opts) == r["K"]
        and r["gold_idx"] == idx
        and r.get("gold_in_list", True) == (idx is not None),
        f"{r['item_id']}: role, target or options differ from frozen study",
    )
    return dict(r, dataset=ds, split=split, gold_in_list=idx is not None)


def compare(reps, out):
    catalog, _ = panel.load_panel()
    workers = load_workers()
    tables = {"metrics": [], "intervals": [], "decomposition": []}
    for ds in CORPORA:
        full = {r["base_id"]: r for r in catalog if r["dataset"] == ds}
        full_rows = list(full.values())
        design = Design.create(ds, full_rows, workers, reps)
        reference = None
        tasks = [
            ("full", "full_v1"),
            ("retrieval", "massive_v1" if ds == "massive" else "retrieval_v1"),
        ]
        if ds != "massive":
            tasks.append(("controlled", ds))
        for arm, task in tasks:
            path = ROOT / "results/logits" / MODEL / task
            run = json.loads((path / "run.json").read_text())
            require((run["model"], run["dataset"]) == (MODEL, task), "unexpected run")
            data = full_rows if arm == "full" else read_rows(panel.LISTS / f"{task}.jsonl.gz")
            rows = [aligned(r, full[r["base_id"]]) for r in data if r.get("dataset", ds) == ds]
            rows.sort(
                key=lambda r: (r["base_id"], r["K"], r["composition"] in ("confusable", "bge"))
            )
            assign(rows, ds, arm)
            records = load_logits(path).to_pylist()
            lookup = {r["item_id"]: r for r in records}
            require(len(lookup) == len(records) == run["n_rows"], "missing or duplicate logits")
            vectors = {}
            for r in rows:
                k = r["item_id"]
                rec = lookup[k]
                require(
                    rec["option_ids"] == r["options"]
                    and rec["gold_idx"] == r["gold_idx"]
                    and rec["hf_revision"] == run["hf_revision"],
                    "score metadata mismatch",
                )
                vectors[k] = rec["logits"]
            tag = dict(dataset=ds, model=MODEL, arm=arm, encoding="native", prompt=run["prompt"])
            events = evaluate(rows, vectors, design, tag, tables, reference)
            if arm == "full":
                reference = events
            print(ds, arm, len(rows), flush=True)
    save(tables, {"model": MODEL, "bootstrap": reps, "seed": SEED}, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reps", type=int, default=REPS)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    if args.reps < 1 or (args.reps != REPS and args.out.resolve() == OUT.resolve()):
        cli.error("Use positive repetitions and a separate output directory for a short run.")
    compare(args.reps, args.out)
