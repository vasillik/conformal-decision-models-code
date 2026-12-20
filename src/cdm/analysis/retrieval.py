"""Fixed-split analysis of complete retrieval_v1 runs.

Calibration samples exactly one variant per request *before* checking for the
gold label. Coverage of the resulting sets is targeted conditional on retrieval.
All variants, including retrieval failures, enter the end-to-end denominators.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np
import yaml
from scipy.special import logsumexp

from cdm.analysis.temperature import fit_temperature
from cdm.conformal.calibrate import conformal_quantile, prediction_sets
from cdm.conformal.scores import Probs, label_scores
from cdm.infer.torch_runner import input_digest, load_logits
from cdm.models.request import requests_from_rows

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ("clinc150", "banking77")
GENERATORS = ("tfidf", "bge")
KS = (5, 10, 20)
SEED = 20261220
ALPHA = 0.1


def validate_rows(rows: list[dict]) -> None:
    """Check all six variants and missing-label semantics before filtering any rows."""
    if not rows or len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("empty input or duplicate item_id")
    for base, it in groupby(sorted(rows, key=lambda x: x["base_id"]), key=lambda x: x["base_id"]):
        panel = list(it)
        expected = {(k, g) for k in KS for g in GENERATORS}
        if len(panel) != 6 or {(r["K"], r["composition"]) for r in panel} != expected:
            raise ValueError(f"{base}: incomplete or duplicate variants")
        if len({(r["split"], r["text"], r["gold"]) for r in panel}) != 1:
            raise ValueError(f"{base}: inconsistent split, text or gold")
        for r in panel:
            opts, k, gold = r["options"], r["K"], r["gold"]
            scores = np.asarray(r["retrieval_scores"])
            idx = opts.index(gold) if gold in opts else None
            if (
                r["dataset"] not in DATASETS
                or not base.startswith(r["dataset"] + ":")
                or r["split"] not in ("fit", "cal", "test", "excluded")
                or k != len(opts)
                or k != len(set(opts))
                or sorted(opts) != sorted(r["ranked_options"])
                or scores.shape != (k,)
                or not np.isfinite(scores).all()
                or np.any(np.diff(scores) > 0)
                or idx != r["gold_idx"]
                or (idx is not None) != r["gold_in_list"]
                or (idx is not None and type(r["gold_idx"]) is not int)
            ):
                raise ValueError(f"{r['item_id']}: invalid list, ranking, split or gold_idx")


def request_digest(rows: list[dict]) -> str:
    """Reconstruct the runner's exact ordered input, including displayed texts."""
    labels = json.loads((ROOT / "artifacts/lists/retrieval_v1_labels.json").read_text())
    text = dict(zip(labels["ids"], labels["labels"], strict=True))
    cfg = yaml.safe_load((ROOT / "configs/data/retrieval_v1.yaml").read_text())
    req = {q.item_id: q for q in requests_from_rows(rows, text, cfg["instruction"])}
    return input_digest([sorted(rows, key=lambda x: x["item_id"])], req)


def load_scored(rows: list[dict], run_dir: Path, model: str) -> list[dict]:
    """Strict join. A skipped inference is never treated as a retrieval miss."""
    validate_rows(rows)
    run = json.loads((run_dir / "run.json").read_text())
    if (
        run["dataset"] != "retrieval_v1"
        or run["n_rows"] != len(rows)
        or run["model"] != model
        or run["input_sha256"] != request_digest(rows)
    ):
        raise ValueError(f"{run_dir}: incompatible model, row count or input digest")
    table = load_logits(run_dir)
    by_id = {r["item_id"]: r for r in table.to_pylist()}
    if len(table) != len(by_id):
        raise ValueError(f"{run_dir}: duplicate logit item_id")
    mismatches = set(by_id).symmetric_difference(r["item_id"] for r in rows)
    if mismatches:
        raise ValueError(f"{run_dir}: {len(mismatches)} unmatched IDs, e.g. {min(mismatches)}")
    output = []
    for r in rows:
        rec = by_id[r["item_id"]]
        z = np.asarray(rec["logits"], dtype=float)
        if (
            any(rec[k] != r[k] for k in ("split", "base_id", "K", "composition", "gold_idx"))
            or any(rec[k] != run[k] for k in ("model", "dataset", "hf_revision", "prompt"))
            or r["options"] != rec["option_ids"]
            or z.shape != (r["K"],)
            or not np.isfinite(z).all()
        ):
            raise ValueError(f"{r['item_id']}: mismatched logit metadata, options or scores")
        output.append({**r, "logits": rec["logits"]})
    return output


def metrics(truth: np.ndarray, sets: np.ndarray, k: np.ndarray) -> dict:
    """truth is one-hot for a retrieved gold, all false when absent."""
    present = truth.any(axis=1)
    hit = (sets & truth).any(axis=1)
    sizes = sets.sum(axis=1)
    single = sizes == 1
    n, retrieved, covered = len(k), int(present.sum()), int(hit.sum())
    accepted = int(single.sum())
    wrong = int((single & ~hit).sum())
    return {
        "n": n,
        "retrieved": retrieved,
        "covered": covered,
        "accepted": accepted,
        "deferred": n - accepted,
        "wrong_singleton": wrong,
        "accepted_without_gold": int((single & ~present).sum()),
        "wrong_multi": int(((sizes > 1) & ~hit).sum()),
        "empty": int((sizes == 0).sum()),
        "full": int((sizes == k).sum()),
        "mean_size": float(sizes.mean()),
        "p95_size": int(np.quantile(sizes, 0.95, method="higher")),
        "relative_size": float((sizes / k).mean()),
        "recall": retrieved / n,
        "coverage": covered / n,
        "coverage_if_retrieved": covered / retrieved if retrieved else None,
        "automation": accepted / n,
        "selective_risk": wrong / accepted if accepted else None,
        "undefined": [
            reason
            for count, reason in ((retrieved, "no_gold_retrieved"), (accepted, "no_singletons"))
            if not count
        ],
    }


@dataclass
class Panel:
    """All arrays use base-ID order, then K, then TF-IDF before BGE."""

    dataset: str
    generators: tuple[str, ...]
    rows: list[dict]
    test: np.ndarray
    cal: np.ndarray
    fit: np.ndarray
    k: np.ndarray
    truth: np.ndarray
    groups: dict[str, np.ndarray]
    gap_medians: dict[str, float]

    @classmethod
    def create(cls, rows: list[dict], dataset: str, generator: str = "both") -> Panel:
        generators = GENERATORS if generator == "both" else (generator,)
        if dataset not in DATASETS or not set(generators) <= set(GENERATORS):
            raise ValueError("unexpected dataset or generator")
        source = [r for r in rows if r["dataset"] == dataset]
        validate_rows(source)
        data = sorted(
            (r for r in source if r["composition"] in generators and r["split"] != "excluded"),
            key=lambda r: (r["base_id"], r["K"], generators.index(r["composition"])),
        )
        split = np.array([r["split"] for r in data])
        fit, cal, test = [np.flatnonzero(split == s) for s in ("fit", "cal", "test")]
        width = len(KS) * len(generators)
        if not (fit.size and cal.size and test.size):
            raise ValueError(f"{dataset}: empty fit, cal or test")
        rng = np.random.default_rng([SEED, 0, DATASETS.index(dataset)])
        cal = cal[::width] + rng.integers(width, size=len(cal) // width)
        k = np.array([r["K"] for r in data])
        g = np.array([r["composition"] for r in data])
        truth = np.zeros((len(data), max(KS)), dtype=bool)
        for i, r in enumerate(data):
            if r["gold_idx"] is not None:
                truth[i, r["gold_idx"]] = True
        gap = np.array([r["retrieval_scores"][0] - r["retrieval_scores"][1] for r in data])
        medians = {gen: float(np.median(gap[fit][g[fit] == gen])) for gen in generators}
        high = gap > np.array([medians[gen] for gen in g])
        groups = {
            "pool": np.repeat("all", len(data)),
            "K": k.astype(str),
            "generator": g,
            "joint": np.array([f"{r['K']}/{r['composition']}" for r in data]),
            "K_gap": np.array(
                [f"{n}/{'high' if h else 'low'}" for n, h in zip(k, high, strict=True)]
            ),
        }
        return cls(dataset, generators, data, test, cal, fit, k, truth, groups, medians)

    def test_slices(self) -> dict[str, np.ndarray]:
        slices = {"all": np.arange(len(self.test))}
        for name in ("K", "joint", "K_gap"):
            labels = self.groups[name][self.test]
            for label in np.unique(labels):
                slices[f"K{label}"] = np.flatnonzero(labels == label)
        for g in self.generators:
            slices[g] = np.flatnonzero(self.groups["generator"][self.test] == g)
        return slices

    def summary(self, sets: np.ndarray, slices: dict[str, np.ndarray]) -> dict:
        y, k = self.truth[self.test], self.k[self.test]
        return {name: metrics(y[idx], sets[idx], k[idx]) for name, idx in slices.items()}

    def calibrate(self, scores, group):
        strata = self.groups[group]
        retrieved = self.truth.any(axis=1)
        table, cutoff = {}, np.empty(self.test.size)
        for g in np.unique(strata):
            assigned = self.cal[strata[self.cal] == g]
            hits = assigned[retrieved[assigned]]
            q = conformal_quantile(scores[hits][self.truth[hits]], ALPHA)
            cutoff[strata[self.test] == g] = q
            table[str(g)] = {
                "assigned": len(assigned),
                "retrieved": len(hits),
                "threshold": q if np.isfinite(q) else None,
                "full_by_default": not np.isfinite(q),
            }
        return table, cutoff

    def design(self) -> dict:
        assigned = [self.rows[i]["item_id"] for i in self.cal]
        width = len(KS) * len(self.generators)
        test = self.test
        return {
            "dataset": self.dataset,
            "generators": self.generators,
            "seed": SEED,
            "alpha": ALPHA,
            "fit_requests": len(self.fit) // width,
            "cal_requests": len(self.cal),
            "cal_retrieved": int(self.truth[self.cal].sum()),
            "cal_ids_sha256": hashlib.sha256("\n".join(assigned).encode()).hexdigest(),
            "cal_assignment": assigned,
            "test_requests": len(test) // width,
            "gap_medians": self.gap_medians,
            "test_lists": {
                key: {"n": len(i), "retrieved": int(self.truth[test[i]].sum())}
                for key, i in self.test_slices().items()
            },
        }

    def analyze(self, n_boot: int) -> dict:
        logits = [np.asarray(r["logits"], dtype=float) for r in self.rows]
        fit = self.fit[self.truth[self.fit].any(axis=1)]
        if len(fit) == 0:
            raise ValueError(f"{self.dataset}: no retrieved fit labels for temperature fitting")
        temperature = fit_temperature([logits[i] for i in fit], self.truth[fit].argmax(axis=1))
        report = {"design": self.design()}
        slices = self.test_slices()
        for name, t in (("raw", 1.0), ("fit", temperature)):
            p = Probs.from_logits(logits, t)
            idx = self.test
            best = p.p[idx].argmax(axis=1)
            top = np.arange(p.p.shape[1]) == best[:, None]
            result = {
                "temperature": t,
                "top1": self.summary(top, slices),
                "max_p_0.90": self.summary(top & (p.p[idx] >= 0.9), slices),
            }
            present = idx[self.truth[idx].any(axis=1)]
            nll = [
                logsumexp(logits[i] / t) - logits[i][self.rows[i]["gold_idx"]] / t for i in present
            ]
            brier = ((p.p[present] - self.truth[present]) ** 2).sum(axis=1)
            result["probability_quality_if_retrieved"] = {
                "n": len(present),
                "nll": float(np.mean(nll)) if nll else None,
                "brier": float(np.mean(brier)) if nll else None,
                "undefined": None if nll else "no_gold_retrieved",
            }
            for method in ("lac", "aps"):
                # Reuse the same APS uniforms and tie keys across temperatures and models.
                rng = np.random.default_rng([SEED, 1, DATASETS.index(self.dataset)])
                scores = label_scores(method, p, rng)
                for rule in self.groups:
                    table, q = self.calibrate(scores, rule)
                    sets = prediction_sets(scores[idx], p.mask[idx], q)
                    key = f"{method}/{rule}"
                    result[key] = {"thresholds": table, "metrics": self.summary(sets, slices)}
                    if method == "lac":
                        empty = ~sets.any(axis=1)
                        sets[empty] = top[empty]
                        result[key]["nonempty"] = self.summary(sets, slices)
                if method == "lac" and name == "raw":
                    report["K20_gap_minus_pool"] = self.bootstrap(scores, n_boot)
            report[name] = result
        return report

    def bootstrap(self, scores, n_boot):
        """Refit both raw LAC rules on resampled assigned requests. Keep test pairs together."""
        rng = np.random.default_rng([SEED, 2, DATASETS.index(self.dataset)])
        test = self.test[self.k[self.test] == 20].reshape(-1, len(self.generators))
        # Two lowest scores suffice to decide singleton status. Ties are retained.
        first, second = np.sort(scores, axis=1)[:, :2].T
        retrieved = self.truth.any(axis=1)
        gold = np.full(len(scores), np.inf)
        gold[retrieved] = scores[self.truth]
        strata = self.groups["K_gap"]
        group = (strata == "20/high").astype(int)
        deltas = []
        for rep in range(n_boot + 1):
            cal = self.cal if rep == 0 else rng.choice(self.cal, size=self.cal.size)
            cal = cal[retrieved[cal]]
            pool = conformal_quantile(gold[cal], ALPHA)
            by_gap = np.array(
                [
                    conformal_quantile(gold[cal[strata[cal] == label]], ALPHA)
                    for label in ("20/low", "20/high")
                ]
            )
            ids = (test if rep == 0 else test[rng.integers(len(test), size=len(test))]).ravel()
            found = retrieved[ids]
            values = []
            for q in (pool, by_gap[group[ids]]):
                hit = found & (gold[ids] <= q)
                single = (first[ids] <= q) & (second[ids] > q)
                values.append(
                    np.array(
                        [
                            hit.mean(),
                            hit.sum() / found.sum() if found.any() else np.nan,
                            single.mean(),
                            (~hit[single]).mean() if single.any() else np.nan,
                        ]
                    )
                )
            deltas.append(values[1] - values[0])
        out = {"replicates": n_boot}
        for key, series in zip(
            ("coverage", "coverage_if_retrieved", "automation", "selective_risk"),
            np.array(deltas).T,
            strict=True,
        ):
            valid = series[1:][np.isfinite(series[1:])]
            out[key] = {
                "estimate": float(series[0]) if np.isfinite(series[0]) else None,
                "defined": len(valid),
                "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
                "undefined": None if np.isfinite(series[0]) else "zero_denominator",
            }
        return out
