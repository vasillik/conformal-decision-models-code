"""Frozen MASSIVE evaluation, conditional on the trained retrieval indices and fit set.

Calibration and risk roles have one previously assigned list per request.
The test role keeps six paired lists. The primary contrast is the change
between high and low retrieval gaps for pooled LAC on retrieved K=20 lists.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
import yaml
from scipy.special import logsumexp

from cdm.analysis.retrieval import ALPHA, GENERATORS, KS, ROOT, Panel
from cdm.conformal.calibrate import conformal_quantile, prediction_sets
from cdm.conformal.scores import Probs, label_scores
from cdm.infer.torch_runner import input_digest, load_logits
from cdm.models.request import requests_from_rows

SEED = 20261222
PRIMARY_MODELS = ("clef", "qwen3.8-27b")
ROSTER = {"fit": 500, "cal": 2001, "risk": 1000, "test": 2929}
CELLS = {(k, g) for k in KS for g in GENERATORS}
ENDPOINTS = (
    "coverage",
    "coverage_if_retrieved",
    "automation",
    "selective_risk",
    "low_if_retrieved",
    "high_if_retrieved",
    "high_minus_low_if_retrieved",
)


def load_workers() -> dict[str, str]:
    body = (ROOT / "results/logits/_prep/massive_workers.json").read_bytes()
    report = json.loads((ROOT / "artifacts/lists/massive_v1_report.json").read_text())
    if hashlib.sha256(body).hexdigest() != report["worker_mapping_sha256"]:
        raise ValueError("MASSIVE worker map differs from its manifest")
    return json.loads(body)


def validate_rows(rows: list[dict], workers: dict[str, str]) -> None:
    if not rows or len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("empty input or duplicate item_id")
    bases = {r["base_id"] for r in rows}
    if set(workers) != bases or any(
        not isinstance(w, str) or not w.strip() for w in workers.values()
    ):
        raise ValueError("missing, empty or unexpected worker IDs")

    def base_key(r):
        return r["base_id"]

    for base, it in groupby(sorted(rows, key=base_key), key=base_key):
        panel = list(it)
        role = panel[0]["split"]
        n = len(CELLS) if role in ("fit", "test") else 1
        cells = {(r["K"], r["composition"]) for r in panel}
        if (
            role not in ROSTER
            or len({(r["text"], r["gold"], r["split"]) for r in panel}) != 1
            or len(panel) != n
            or len(cells) != n
            or not cells.issubset(CELLS)
        ):
            raise ValueError(f"{base}: invalid role or list assignments")
        for r in panel:
            k, opts = r["K"], r["options"]
            scores = np.asarray(r["retrieval_scores"])
            expected = opts.index(r["gold"]) if r["gold"] in opts else None
            if (
                r["dataset"] != "massive"
                or not base.startswith("massive:en-US:")
                or r["item_id"] != f"{base}|K{k}|{r['composition']}"
                or len(opts) != k
                or len(set(opts)) != k
                or sorted(opts) != sorted(r["ranked_options"])
                or scores.shape != (k,)
                or not np.isfinite(scores).all()
                or np.any(np.diff(scores) > 0)
                or expected != r["gold_idx"]
                or (expected is not None and type(r["gold_idx"]) is not int)
                or r["gold_in_list"] is not (expected is not None)
            ):
                raise ValueError(f"{r['item_id']}: invalid list or gold_idx")


def request_digest(rows: list[dict]) -> str:
    labels = json.loads((ROOT / "artifacts/lists/massive_v1_labels.json").read_text())
    text = dict(zip(labels["ids"], labels["labels"], strict=True))
    cfg = yaml.safe_load((ROOT / "configs/data/massive_v1.yaml").read_text())
    req = {q.item_id: q for q in requests_from_rows(rows, text, cfg["instruction"])}
    return input_digest([sorted(rows, key=lambda r: r["item_id"])], req)


def check_roster(rows):
    counts = Counter(r["split"] for r in rows)
    expected = {s: n * (6 if s in ("fit", "test") else 1) for s, n in ROSTER.items()}
    if counts != expected:
        raise ValueError(f"Unexpected MASSIVE list counts {counts}")


def load_scored(rows: list[dict], run_dir: Path, model: str) -> list[dict]:
    """Strictly match final shards to the assigned lists and rendered model inputs."""
    validate_rows(rows, load_workers())
    check_roster(rows)
    run = json.loads((run_dir / "run.json").read_text())
    if (
        run["dataset"] != "massive_v1"
        or run["n_rows"] != len(rows)
        or run["model"] != model
        or run["input_sha256"] != request_digest(rows)
    ):
        raise ValueError(f"{run_dir}: incompatible MASSIVE run or inputs")
    logits = load_logits(run_dir)
    by_id = {r["item_id"]: r for r in logits.to_pylist()}
    if len(logits) != len(by_id) or set(by_id) != {r["item_id"] for r in rows}:
        raise ValueError(f"{run_dir}: duplicate, missing or unexpected model outputs")
    scored = []
    for r in rows:
        rec = by_id[r["item_id"]]
        z = np.asarray(rec["logits"], dtype=float)
        if (
            any(rec[k] != run[k] for k in ("dataset", "model", "hf_revision", "prompt"))
            or any(rec[k] != r[k] for k in ("base_id", "split", "composition", "K", "gold_idx"))
            or rec["option_ids"] != r["options"]
            or z.shape != (r["K"],)
            or not np.isfinite(z).all()
        ):
            raise ValueError(f"{r['item_id']}: inconsistent scores or metadata")
        scored.append({**r, "logits": rec["logits"]})
    return scored


def paired_samples(cal, test, workers, n_boot, unit):
    """Sample requests per split or whole workers across both splits.

    test has one row per request and both K=20 generators in columns.
    A single worker bootstrap weight applies to every row of that worker.
    """
    if unit not in ("request", "worker"):
        raise ValueError(unit)
    rng = np.random.default_rng([SEED, 2 if unit == "request" else 3])
    unique, indices = np.unique(workers[np.r_[cal, test[:, 0]]], return_inverse=True)
    for _ in range(n_boot):
        if unit == "request":
            yield rng.choice(cal, size=len(cal)), test[rng.integers(len(test), size=len(test))]
        else:
            counts = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
            weights = counts[indices]
            yield np.repeat(cal, weights[: len(cal)]), np.repeat(test, weights[len(cal) :], axis=0)


def intervals(estimate, values):
    valid = values[np.isfinite(values)]
    out = {"estimate": float(estimate) if np.isfinite(estimate) else None, "defined": len(valid)}
    for label, tail in [("ci95", 0.025), ("ci97_5", 0.0125)]:
        out[label] = np.quantile(valid, [tail, 1 - tail]).tolist() if len(valid) else None
    return out


class MassivePanel(Panel):
    """Use the retrieval study's scoring, denominator and grouping conventions."""

    @classmethod
    def create(cls, rows, workers):
        validate_rows(rows, workers)
        data = sorted(
            rows, key=lambda r: (r["base_id"], r["K"], GENERATORS.index(r["composition"]))
        )
        split = np.array([r["split"] for r in data])
        fit, cal, test = [np.flatnonzero(split == s) for s in ("fit", "cal", "test")]
        if not (fit.size and cal.size and test.size and (split == "risk").any()):
            raise ValueError("every role needs at least one request")
        k = np.array([r["K"] for r in data])
        generator = np.array([r["composition"] for r in data])
        truth = np.zeros((len(data), max(KS)), dtype=bool)
        for i, r in enumerate(data):
            if r["gold_idx"] is not None:
                truth[i, r["gold_idx"]] = True
        gap = np.array([r["retrieval_scores"][0] - r["retrieval_scores"][1] for r in data])
        medians = {g: float(np.median(gap[fit][generator[fit] == g])) for g in GENERATORS}
        high = gap > np.array([medians[g] for g in generator])
        groups = {
            "pool": np.repeat("all", len(data)),
            "K": k.astype(str),
            "generator": generator,
            "joint": np.array([f"{r['K']}/{r['composition']}" for r in data]),
            "K_gap": np.array(
                [f"{n}/{'high' if h else 'low'}" for n, h in zip(k, high, strict=True)]
            ),
        }
        panel = cls("massive", GENERATORS, data, test, cal, fit, k, truth, groups, medians)
        panel.workers = np.array([workers[r["base_id"]] for r in data])
        return panel

    def design(self):
        out = super().design()
        out["seed"] = SEED
        out.pop("cal_assignment")
        out["roles_sha256"] = {
            role: hashlib.sha256(
                "\n".join(row["item_id"] for row in self.rows if row["split"] == role).encode()
            ).hexdigest()
            for role in ROSTER
        }
        out["cal_workers"] = len(set(self.workers[self.cal]))
        out["test_workers"] = len(set(self.workers[self.test]))
        out["shared_workers"] = len(set(self.workers[self.cal]) & set(self.workers[self.test]))
        out["risk_requests"] = sum(r["split"] == "risk" for r in self.rows)
        return out

    def analyze(self, n_boot):
        if n_boot < 1:
            raise ValueError("expected positive bootstrap count")
        p = Probs.from_logits([r["logits"] for r in self.rows])
        idx = self.test
        top = np.arange(p.p.shape[1]) == p.p[idx].argmax(axis=1)[:, None]
        slices = self.test_slices()
        raw = {
            "temperature": 1.0,
            "top1": self.summary(top, slices),
            "max_p_0.90": self.summary(top & (p.p[idx] >= 0.9), slices),
        }
        present = idx[self.truth[idx].any(axis=1)]
        z = [np.asarray(self.rows[i]["logits"]) for i in present]
        nll = [logsumexp(v) - v[self.rows[i]["gold_idx"]] for v, i in zip(z, present, strict=True)]
        brier = ((p.p[present] - self.truth[present]) ** 2).sum(axis=1)
        raw["probability_quality_if_retrieved"] = {
            "n": len(present),
            "nll": float(np.mean(nll)) if nll else None,
            "brier": float(np.mean(brier)) if nll else None,
        }
        rng = np.random.default_rng([SEED, 1])
        for method in ("lac", "aps"):
            scores = label_scores(method, p, rng)
            for rule in self.groups:
                table, q = self.calibrate(scores, rule)
                sets = prediction_sets(scores[idx], p.mask[idx], q)
                key = f"{method}/{rule}"
                raw[key] = {"thresholds": table, "metrics": self.summary(sets, slices)}
                if method == "lac":
                    empty = ~sets.any(axis=1)
                    sets[empty] = top[empty]
                    raw[key]["nonempty"] = self.summary(sets, slices)
        return {"design": self.design(), "raw": raw, "K20": self.bootstrap(1 - p.p, n_boot)}

    def bootstrap(self, scores, n_boot):
        test = self.test[self.k[self.test] == 20].reshape(-1, len(GENERATORS))
        present = self.truth.any(axis=1)
        gold = np.full(len(scores), np.inf)
        gold[present] = scores[self.truth]
        high = self.groups["K_gap"] == "20/high"
        first, second = np.sort(scores, axis=1)[:, :2].T

        def estimate(cal, sample):
            if not len(cal) or not len(sample):
                return np.full((3, len(ENDPOINTS)), np.nan)
            found = cal[present[cal]]
            q = conformal_quantile(gold[found], ALPHA)
            c20 = found[self.k[found] == 20]
            thresholds = [
                conformal_quantile(gold[c20[high[c20] == flag]], ALPHA) for flag in (False, True)
            ]
            ids = sample.ravel()
            good = present[ids]
            upper = high[ids]
            values = []
            for cutoff in (q, np.where(upper, thresholds[1], thresholds[0])):
                hit = good & (gold[ids] <= cutoff)
                accepted = (first[ids] <= cutoff) & (second[ids] > cutoff)
                low, hi = [
                    hit[m].mean() if m.any() else np.nan for m in (good & ~upper, good & upper)
                ]
                values.append(
                    np.array(
                        [
                            hit.mean(),
                            hit[good].mean() if good.any() else np.nan,
                            accepted.mean(),
                            (~hit[accepted]).mean() if accepted.any() else np.nan,
                            low,
                            hi,
                            hi - low,
                        ]
                    )
                )
            return np.array([*values, values[1] - values[0]])

        point = estimate(self.cal, test)
        summary = {"replicates": n_boot}
        for unit in ("request", "worker"):
            samples = paired_samples(self.cal, test, self.workers, n_boot, unit)
            sim = np.array([estimate(cal, sample) for cal, sample in samples])
            summary[unit] = {
                rule: {key: intervals(point[i, j], sim[:, i, j]) for j, key in enumerate(ENDPOINTS)}
                for i, rule in enumerate(("pool", "K_gap", "K_gap_minus_pool"))
            }
        return summary


def primary_result(model, bootstrap):
    """Apply the prespecified two-model criterion only to the full confirmatory run."""
    effect = bootstrap["worker"]["pool"]["high_minus_low_if_retrieved"]
    if model not in PRIMARY_MODELS or bootstrap["replicates"] != 2000:
        status = "descriptive"
    elif effect["estimate"] is None or effect["defined"] != bootstrap["replicates"]:
        status = "insufficient_or_undefined"
    elif effect["ci97_5"][0] > 0.03:
        status = "confirmed"
    else:
        status = "not_confirmed"
    return {**effect, "margin": 0.03, "status": status}
