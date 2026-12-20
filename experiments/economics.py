"""Exploratory paired routing transitions and loss at K=20, archived raw LAC and APS."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cdm.analysis import massive, retrieval
from cdm.conformal.calibrate import conformal_quantile
from cdm.conformal.scores import Probs, label_scores
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "economics"
MODELS = ("clef", "qwen3.8-27b", "glide-27b", "kev-27b", "laya-421m", "karpo-31b")
COSTS = (0, 0.05, 0.10, 0.25, 0.50, 1)
# Cost multiplier for a final error on a retrieval miss, reviewer error on hits, on misses.
SCENARIOS = {
    "ideal": (1, 0, 0),
    "review_05": (1, 0.05, 0.05),
    "hard_misses": (1, 0.05, 0.25),
    "menu_only": (1, 0.05, 1),
    "miss_cost_2": (2, 0, 0),
    "miss_cost_2_hard": (2, 0.05, 0.25),
}
STATES = ("empty", "one_wrong", "one_right", "many_wrong", "many_right")
N_BOOT = 2000


def read(path):
    return json.loads(path.read_text())


def draws(panel, test):
    if panel.dataset == "massive":
        yield from massive.paired_samples(panel.cal, test, panel.workers, N_BOOT, "worker")
    else:
        rng = np.random.default_rng([retrieval.SEED, 2, retrieval.DATASETS.index(panel.dataset)])
        for _ in range(N_BOOT):
            yield (
                rng.choice(panel.cal, size=len(panel.cal)),
                test[rng.integers(len(test), size=len(test))],
            )


def states(first, second, gold, present, threshold):
    """Exact 0/1/many and coverage codes. Works with actual randomized APS label scores."""
    included = present & (gold <= threshold)
    return (first <= threshold).astype(np.int8) + 2 * (second <= threshold) + included


class Transitions:
    """Encode four retriever/gap cells × two retrieval outcomes × two five-state codes."""

    def __init__(self, panel, scores):
        self.panel = panel
        self.test = panel.test[panel.k[panel.test] == 20].reshape(-1, 2)
        self.present = panel.truth.any(axis=1)
        self.gold = np.full(len(scores), np.inf)
        self.gold[self.present] = scores[panel.truth]
        self.first, self.second = np.sort(scores, axis=1)[:, :2].T
        self.high = panel.groups["K_gap"] == "20/high"
        bge = panel.groups["generator"] == "bge"
        self.offset = 100 * bge + 50 * self.high + 25 * (~self.present)
        self.test_ids = self.test.ravel()
        self.requests = np.array([r["base_id"] for r in panel.rows])[self.test_ids]
        self.workers = panel.workers[self.test_ids] if panel.dataset == "massive" else None
        self.codes, self.thresholds = self.encode(panel.cal, self.test)
        # Point check against explicit membership including common APS uniforms.
        full_scores = scores[self.test_ids]
        for j, q in enumerate(self.thresholds):
            sets = full_scores <= q[:, None]
            size = sets.sum(axis=1)
            covered = (sets & panel.truth[self.test_ids]).any(axis=1)
            direct = (size >= 1).astype(int) + 2 * (size >= 2) + covered
            np.testing.assert_array_equal(direct, self.codes // (5 if j == 0 else 1) % 5)

    def encode(self, cal, test):
        found = cal[self.present[cal]]
        pooled = conformal_quantile(self.gold[found], 0.1)
        c20 = found[self.panel.k[found] == 20]
        lo, hi = [
            conformal_quantile(self.gold[c20[self.high[c20] == flag]], 0.1)
            for flag in (False, True)
        ]
        ids = test.ravel()
        thresholds = (np.full(len(ids), pooled), np.where(self.high[ids], hi, lo))
        first, second, truth, ok = (
            self.first[ids],
            self.second[ids],
            self.gold[ids],
            self.present[ids],
        )
        old, new = [states(first, second, truth, ok, q) for q in thresholds]
        return self.offset[ids] + 5 * old + new, thresholds

    def histograms(self):
        def hist(cal, test):
            return np.bincount(self.encode(cal, test)[0], minlength=200)

        panel = self.panel
        rows = [np.bincount(self.codes, minlength=200)]
        rows.extend(hist(cal, test) for cal, test in draws(panel, self.test))
        if self.workers is not None:
            # One author is removed simultaneously from calibration and test. Fit stays fixed.
            c = panel.workers[panel.cal]
            t = panel.workers[self.test[:, 0]]
            for worker in np.union1d(c, t):
                rows.append(hist(panel.cal[c != worker], self.test[t != worker]))
        return np.asarray(rows)


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den != 0)


def summary(x, key):
    draws = x[1 : N_BOOT + 1]
    valid = np.isfinite(draws)
    lo, hi = np.quantile(draws[valid], [0.025, 0.975]) if valid.any() else (None, None)
    return {
        key: x[0] if np.isfinite(x[0]) else None,
        key + "_lo": lo,
        key + "_hi": hi,
        key + "_undefined": int((~valid).sum()),
        key + "_undefined_fraction": float((~valid).mean()),
    }


def loss_base(errors, accepted_misses, deferred, total_misses, scenario):
    """Expected total error cost before charging for review, in units of one hit error."""
    multiplier, p_hit, p_miss = SCENARIOS[scenario]
    review_misses = total_misses - accepted_misses
    return (
        (errors - accepted_misses)
        + multiplier * accepted_misses
        + p_hit * (deferred - review_misses)
        + multiplier * p_miss * review_misses
    )


def scenarios(output, meta, n, counts, total_misses):
    old, e0, miss0 = counts["pooled"]
    new, e1, miss1 = counts["grouped"]
    deferred_delta = old - new
    for name in SCENARIOS:
        before = loss_base(e0, miss0, n - old, total_misses, name)
        after = loss_base(e1, miss1, n - new, total_misses, name)
        diff = after - before
        roots = ratio(-diff, deferred_delta)
        valid = roots[1 : N_BOOT + 1]
        slopes = deferred_delta[1 : N_BOOT + 1]
        output["break_even"].append(
            {
                **meta,
                "scenario": name,
                "intercept": diff[0],
                "slope": deferred_delta[0],
                **summary(roots, "c_star"),
                "positive_slope_fraction": float((slopes > 0).mean()),
                "negative_slope_fraction": float((slopes < 0).mean()),
                "root_in_unit_interval_fraction": float(((valid >= 0) & (valid <= 1)).mean()),
            }
        )
        for c in COSTS:
            change = 1000 * (diff + c * deferred_delta) / n
            output["costs"].append(
                {
                    **meta,
                    "scenario": name,
                    "c": c,
                    "loss_before_1000": 1000 * (before[0] + c * (n[0] - old[0])) / n[0],
                    "loss_after_1000": 1000 * (after[0] + c * (n[0] - new[0])) / n[0],
                    **summary(change, "delta_loss_1000"),
                }
            )


def record_events(output, meta, obj, hist, mask):
    codes = np.arange(200)
    old, new = codes // 5 % 5, codes % 5
    miss = codes // 25 % 2 == 1
    old_one, new_one = np.isin(old, [1, 2]), np.isin(new, [1, 2])
    events = {
        "pooled": old_one,
        "grouped": new_one,
        "added": ~old_one & new_one,
        "removed": old_one & ~new_one,
        "retained": old_one & new_one,
        "added_from_empty": (old == 0) & new_one,
        "added_from_many": (old > 2) & new_one,
        "removed_to_empty": old_one & (new == 0),
        "removed_to_many": old_one & (new > 2),
    }

    def count(what):
        return hist[:, mask & what].sum(axis=1)

    def unique(what):
        keep = (mask & what)[obj.codes]
        return {
            "requests": len(np.unique(obj.requests[keep])),
            "workers": len(np.unique(obj.workers[keep])) if obj.workers is not None else None,
        }

    n = count(mask)
    counts = {}
    for key, event in events.items():
        wrong = event & ((old == 1) | (new == 1))
        missing = event & miss
        total, e, m = count(event), count(wrong), count(missing)
        counts[key] = (total, e, m)
        output["policies"].append(
            {
                **meta,
                "event": key,
                "n": n[0],
                "count": total[0],
                "correct": total[0] - e[0],
                "wrong": e[0],
                "misses": m[0],
                **unique(event),
                **{"wrong_" + k: v for k, v in unique(wrong).items()},
                **{"miss_" + k: v for k, v in unique(missing).items()},
                "no_event_fraction": float((total[1 : N_BOOT + 1] == 0).mean()),
                "no_error_fraction": float((e[1 : N_BOOT + 1] == 0).mean()),
                "no_miss_fraction": float((m[1 : N_BOOT + 1] == 0).mean()),
                **summary(1000 * total / n, "count_1000"),
                **summary(1000 * e / n, "wrong_1000"),
                **summary(1000 * m / n, "miss_1000"),
                **summary(ratio(e, total), "selective_risk"),
            }
        )
    for name, other in (("pooled", "removed"), ("grouped", "added")):
        np.testing.assert_array_equal(counts[name], np.add(counts["retained"], counts[other]))
    a, e, m = counts["pooled"]
    b, f, h = counts["grouped"]
    deltas = {
        "automation": (b - a) / n,
        "delta_wrong_1000": 1000 * (f - e) / n,
        "delta_miss_1000": 1000 * (h - m) / n,
        "delta_deferred_1000": 1000 * (a - b) / n,
        "selective_risk": ratio(f, b) - ratio(e, a),
    }
    output["deltas"].append(
        {
            **meta,
            "n": n[0],
            "wrong_before": e[0],
            "wrong_after": f[0],
            "deferred_before": n[0] - a[0],
            "deferred_after": n[0] - b[0],
            **{k: v for name, x in deltas.items() for k, v in summary(x, name).items()},
        }
    )
    for i, origin in enumerate(STATES):
        for j, destination in enumerate(STATES):
            event = (old == i) & (new == j)
            total = count(event)
            missing = count(event & miss)
            output["transitions"].append(
                {
                    **meta,
                    "before": origin,
                    "after": destination,
                    "n": n[0],
                    "count": total[0],
                    "misses": missing[0],
                    **unique(event),
                    "no_event_fraction": float((total[1 : N_BOOT + 1] == 0).mean()),
                    **summary(1000 * total / n, "count_1000"),
                }
            )
    old_by_size = {"0": old == 0, "1": old_one, "many": old > 2}
    new_by_size = {"0": new == 0, "1": new_one, "many": new > 2}
    for size_a, origin_mask in old_by_size.items():
        for size_b, destination_mask in new_by_size.items():
            event = origin_mask & destination_mask
            total = count(event)
            output["matrix"].append(
                {
                    **meta,
                    "before": size_a,
                    "after": size_b,
                    "n": n[0],
                    "count": total[0],
                    "misses": count(event & miss)[0],
                    "covered_before": count(event & np.isin(old, [2, 4]))[0],
                    "covered_after": count(event & np.isin(new, [2, 4]))[0],
                    **unique(event),
                    "no_event_fraction": float((total[1 : N_BOOT + 1] == 0).mean()),
                    **summary(1000 * total / n, "count_1000"),
                }
            )
    if meta["gap"] == "all":
        scenarios(output, meta, n, counts, count(miss))
    if obj.workers is not None and meta["retriever"] == "both" and meta["gap"] == "all":
        for key, data in {
            **deltas,
            "added": counts["added"][0],
            "added_wrong": counts["added"][1],
            "added_misses": counts["added"][2],
            "removed_wrong": counts["removed"][1],
            "removed_misses": counts["removed"][2],
            "removed": counts["removed"][0],
            "added_risk": ratio(counts["added"][1], counts["added"][0]),
            "removed_risk": ratio(counts["removed"][1], counts["removed"][0]),
            **{f"loss_1000_c{c}": 1000 * (f - e + c * (a - b)) / n for c in COSTS},
        }.items():
            leave = data[N_BOOT + 1 :]
            valid = leave[np.isfinite(leave)]
            output["leave_one_out"].append(
                {
                    **meta,
                    "metric": key,
                    "point": data[0] if np.isfinite(data[0]) else None,
                    "n_omissions": len(leave),
                    "undefined": len(leave) - len(valid),
                    "min": valid.min() if valid.size else None,
                    "max": valid.max() if valid.size else None,
                }
            )
    return counts, deltas


def verify(meta, ref, counts, deltas, panel, obj, scores):
    method = meta["score"]
    for event, key in [("pooled", "pool"), ("grouped", "K_gap")]:
        table = ref["raw"][f"{method}/{key}"]
        if panel.calibrate(scores, key)[0] != table["thresholds"]:
            raise ValueError(f"{meta}: changed {key} thresholds")
        expected = table["metrics"]["K20"]
        actual = [x[0] for x in counts[event]]
        if actual != [
            expected[k] for k in ("accepted", "wrong_singleton", "accepted_without_gold")
        ]:
            raise ValueError(f"{meta}: inconsistent {event} totals")
        statuses = obj.codes // (5 if key == "pool" else 1) % 5
        if np.isin(statuses, [2, 4]).sum() != expected["covered"]:
            raise ValueError(f"{meta}: inconsistent {event} coverage")
    if method == "lac":
        if panel.dataset == "massive":
            intervals = ref["K20"]["worker"]["K_gap_minus_pool"]
        else:
            intervals = ref["K20_gap_minus_pool"]
        for key in ("automation", "selective_risk"):
            recorded = intervals[key]
            x = deltas[key]
            np.testing.assert_allclose(
                [x[0], *np.nanquantile(x[1 : N_BOOT + 1], [0.025, 0.975])],
                [recorded["estimate"], *recorded["ci95"]],
                atol=1e-12,
                rtol=0,
            )


def analyze(panel, model, ref, output):
    prob = Probs.from_logits([r["logits"] for r in panel.rows])
    is_massive = panel.dataset == "massive"
    seed = (
        [massive.SEED, 1]
        if is_massive
        else [retrieval.SEED, 1, retrieval.DATASETS.index(panel.dataset)]
    )
    for method in ("lac", "aps"):
        scores = label_scores(method, prob, np.random.default_rng(seed))
        obj = Transitions(panel, scores)
        hist = obj.histograms()
        for gen in ("both", "tfidf", "bge"):
            for gap in ("all", "low", "high"):
                meta = {
                    "dataset": panel.dataset,
                    "model": model,
                    "score": method,
                    "retriever": gen,
                    "gap": gap,
                }
                cell = np.arange(200) // 50
                mask = ((gen == "both") | (cell // 2 == int(gen == "bge"))) & (
                    (gap == "all") | (cell % 2 == int(gap == "high"))
                )
                counts, deltas = record_events(output, meta, obj, hist, mask)
                if gen == "both" and gap == "all":
                    verify(meta, ref, counts, deltas, panel, obj, scores)
        print(panel.dataset, model, method, flush=True)


def run():
    output = defaultdict(list)
    for massive_run in (True, False):
        dataset = "massive_v1" if massive_run else "retrieval_v1"
        rows = list(read_rows(ROOT / f"artifacts/lists/{dataset}.jsonl.gz"))
        for model in MODELS:
            run_dir = RESULTS / "logits" / model / dataset
            if massive_run:
                ref = read(RESULTS / f"massive/{model}.json")
                scored = massive.load_scored(rows, run_dir, model)
                analyze(
                    massive.MassivePanel.create(scored, massive.load_workers()), model, ref, output
                )
            else:
                ref = read(RESULTS / f"retrieval/{model}-both.json")
                scored = retrieval.load_scored(rows, run_dir, model)
                for ds in retrieval.DATASETS:
                    analyze(retrieval.Panel.create(scored, ds), model, ref[ds], output)
            del scored
    OUT.mkdir(exist_ok=True, parents=True)
    for name, records in output.items():
        with (OUT / f"{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    run()
