"""FewRel evaluation conditional on 64 relations, frozen retrievers and fitting data."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binom

from cdm.analysis.massive import PRIMARY_MODELS, intervals
from cdm.analysis.retrieval import GENERATORS, KS, Panel
from cdm.analysis.risk import DELTA, GRID, TARGETS, upper_error
from cdm.conformal.calibrate import prediction_sets
from cdm.conformal.scores import Probs, aps_scores, lac_scores
from cdm.data.retrieval import RankedList
from cdm.infer.torch_runner import (
    check_shards,
    chunks_of,
    input_digest,
    shard_path,
    token_batch_digest,
)
from cdm.models.request import requests_from_rows

SEED = 20261231
TASK = "fewrel_v1"
REPLICATES = 2000
QUOTAS = {"fit": 8, "cal": 30, "risk": 16, "test": 46}
CELLS = tuple((k, g) for k in KS for g in GENERATORS)
MODELS = (*PRIMARY_MODELS, "kev-27b", "glide-27b", "laya-421m", "karpo-31b")
PROMPTS = {
    "clef": "clef-joint-schema-v1",
    "letters": "letters-v1",
    "kev": "kev-encode-v1",
    "glide": "glide-v1",
    "laya": "laya-en-choice-h384-v1",
    "karpo": "karpo-blocks-v1",
}
RISK_FAMILY = len(MODELS) * len(GRID) * len(TARGETS)
RAPS_PENALTY = 0.01


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assigned_cell(base_id):
    key = hashlib.sha256(f"{SEED}/cell/{base_id}".encode()).digest()
    return CELLS[int.from_bytes(key, "big") % len(CELLS)]


def validate_rows(rows, catalog=None):
    """Check role, nesting and permutation before forming any hit-conditioned sample."""
    if not rows or len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("empty input or duplicate item_id")
    counts = Counter()
    for base, group in groupby(
        sorted(rows, key=lambda x: x["base_id"]), key=lambda x: x["base_id"]
    ):
        records = list(group)
        role, label = records[0]["split"], records[0]["gold"]
        cells = {(r["K"], r["composition"]) for r in records}
        expected = {assigned_cell(base)} if role in ("cal", "risk") else set(CELLS)
        if (
            role not in QUOTAS
            or not base.startswith("fewrel:")
            or len({(r["text"], r["gold"], r["split"]) for r in records}) != 1
            or cells != expected
            or len(records) != len(expected)
        ):
            raise ValueError(f"{base}: invalid role or list assignments")
        counts[role, label] += 1
        ranked = {r["composition"]: r for r in sorted(records, key=lambda x: x["K"])}
        for row in records:
            k, source = row["K"], row["composition"]
            opts = row["options"]
            scores = np.asarray(row["retrieval_scores"])
            idx = opts.index(label) if label in opts else None
            if (
                row["dataset"] != "fewrel"
                or row["item_id"] != f"{base}|K{k}|{source}"
                or len(set(opts)) != k
                or len(opts) != k
                or scores.shape != (k,)
                or not np.isfinite(scores).all()
                or np.any(np.diff(scores) > 0)
                or idx != row["gold_idx"]
                or (idx is not None and type(row["gold_idx"]) is not int)
                or row["gold_in_list"] is not (idx is not None)
                or (catalog is not None and not set(opts).issubset(catalog))
            ):
                raise ValueError(f"{row['item_id']}: invalid list or gold index")
            longest = ranked[source]
            prefix = RankedList(longest["ranked_options"], longest["retrieval_scores"]).present(
                base, k, SEED
            )
            if any(row[key] != value for key, value in prefix.items()):
                raise ValueError(f"{row['item_id']}: list order or retrieval prefix changed")
    if catalog is not None:
        expected_counts = {(role, y): n for role, n in QUOTAS.items() for y in catalog}
        if len(catalog) != 64 or counts != expected_counts:
            raise ValueError("FewRel class counts or role quotas changed")


def request_digest(rows, labels, instruction):
    display = dict(zip(labels["ids"], labels["labels"], strict=True))
    if (
        len(display) != len(labels["ids"])
        or len(set(display.values())) != len(display)
        or not all(isinstance(s, str) and s.strip() for s in display.values())
    ):
        raise ValueError("ambiguous FewRel labels")
    requests = {q.item_id: q for q in requests_from_rows(rows, display, instruction)}
    return input_digest([sorted(rows, key=lambda x: x["item_id"])], requests)


def load_scored(rows, folder, model_config, input_sha, guard):
    """Check the complete local input digest and the published prompt token hashes."""
    run = json.loads((folder / "run.json").read_text())
    model = model_config["name"]
    family = model_config["family"]
    expected = {
        "dataset": TASK,
        "model": model,
        "family": family,
        "n_rows": len(rows),
        "hf_id": model_config["hub_id"],
        "hf_revision": model_config["revision"],
        "input_sha256": input_sha,
        "chunk_size": guard["chunk_size"],
        "token_batches": guard["models"][model],
        "prompt": PROMPTS[family],
        "backend": "torch-cpu" if family == "laya" else "torch-cuda",
        "precision": "fp32" if family == "laya" else "bf16",
    }
    if (
        run.get("synthetic", False)
        or guard["rows"] != len(rows)
        or any(run.get(key) != value for key, value in expected.items())
        or run["model_config"] != model_config
    ):
        raise ValueError(f"{folder}: incompatible run or preflight")
    chunks = chunks_of(rows, run["chunk_size"])
    if (
        len(chunks) != run["n_chunks"]
        or len(chunks) != len(run["token_batches"])
        or check_shards(folder, run) != set(range(len(chunks)))
    ):
        raise ValueError(f"{folder}: incomplete run")
    verified = json.loads((folder / "verified.json").read_text())
    if set(verified) != {shard_path(folder, i).name for i in range(len(chunks))}:
        raise ValueError("incomplete shard inventory")
    scored = []
    fields = (
        "dataset",
        "model",
        "family",
        "hf_id",
        "hf_revision",
        "prompt",
        "backend",
        "precision",
        "backend_version",
        "code_commit",
        "chunk_size",
        "token_budget",
    )
    for number, chunk in enumerate(chunks):
        path = shard_path(folder, number)
        if file_hash(path) != verified[path.name]:
            raise ValueError(f"{path}: shard digest mismatch")
        table = pq.read_table(path)
        if len(table) != len(chunk) or json.loads(table.schema.metadata[b"skipped"]):
            raise ValueError(f"{path}: missing or skipped predictions")
        if token_batch_digest(table["token_sha256"].to_pylist()) != run["token_batches"][number]:
            raise ValueError(f"{path}: token digest mismatch")
        for r, rec in zip(chunk, table.to_pylist(), strict=True):
            z = np.asarray(rec["logits"], dtype=float)
            if (
                rec["chunk"] != number
                or rec["n_tokens"] <= 0
                or any(rec[k] != run[k] for k in fields)
                or any(
                    rec[k] != r[k]
                    for k in ("item_id", "base_id", "K", "composition", "split", "gold_idx")
                )
                or rec["option_ids"] != r["options"]
                or z.shape != (r["K"],)
                or not np.isfinite(z).all()
            ):
                raise ValueError(f"{r['item_id']}: inconsistent scores or metadata")
            scored.append({**r, "logits": rec["logits"]})
    return scored


def score_matrices(probs):
    """Share uniforms and tie keys across APS, RAPS, all thresholds and all models."""
    rng = np.random.default_rng([SEED, 1])
    u, keys = rng.random(probs.n), rng.random(probs.p.shape)
    aps = aps_scores(probs, u, keys)
    order = np.lexsort((keys, -np.where(probs.mask, probs.p, -1.0)), axis=1)
    return {
        "lac": lac_scores(probs),
        "aps": aps,
        "raps": aps + RAPS_PENALTY * order.argsort(axis=1),
    }


class FewRelPanel(Panel):
    """Use the archived retrieval study's hit-only calibration and all-list denominators."""

    @classmethod
    def create(cls, rows, catalog=None):
        validate_rows(rows, catalog)
        data = sorted(
            rows, key=lambda r: (r["base_id"], r["K"], GENERATORS.index(r["composition"]))
        )
        split = np.array([r["split"] for r in data])
        fit, cal, risk, test = [np.flatnonzero(split == s) for s in QUOTAS]
        if not all(len(a) for a in (fit, cal, risk, test)):
            raise ValueError("every role needs at least one request")
        k = np.array([r["K"] for r in data])
        gen = np.array([r["composition"] for r in data])
        truth = np.zeros((len(data), max(KS)), dtype=bool)
        for i, r in enumerate(data):
            if r["gold_idx"] is not None:
                truth[i, r["gold_idx"]] = True
        gaps = np.array([r["retrieval_scores"][0] - r["retrieval_scores"][1] for r in data])
        medians = {g: float(np.median(gaps[fit[gen[fit] == g]])) for g in GENERATORS}
        high = gaps > np.array([medians[g] for g in gen])
        groups = {
            "pool": np.repeat("all", len(data)),
            "K": k.astype(str),
            "generator": gen,
            "joint": np.array([f"{n}/{g}" for n, g in zip(k, gen, strict=True)]),
            "K_gap": np.array(
                [f"{n}/{'high' if h else 'low'}" for n, h in zip(k, high, strict=True)]
            ),
        }
        panel = cls("fewrel", GENERATORS, data, test, cal, fit, k, truth, groups, medians)
        panel.risk = risk
        panel.relations = np.array([r["gold"] for r in data])
        panel.high = high
        return panel

    def test_slices(self):
        sections = super().test_slices()
        for k, g in CELLS:
            idx = sections[f"K{k}/{g}"]
            for high, tag in [(False, "low"), (True, "high")]:
                part = idx[self.high[self.test[idx]] == high]
                if len(part):
                    sections[f"K{k}/{g}/{tag}"] = part
        return sections

    def summary(self, sets, slices):
        by_slice = super().summary(sets, slices)
        for record in by_slice.values():
            record["wrong_per_1000"] = 1000 * record["wrong_singleton"] / record["n"]
            record["wrong_missing_per_1000"] = 1000 * record["accepted_without_gold"] / record["n"]
        return by_slice

    def design(self):
        result = super().design()
        result.pop("cal_assignment")
        result["seed"] = SEED
        result["relations"] = len(np.unique(self.relations))
        result["risk_requests"] = len(self.risk)
        result["calibration"] = {}
        for k, g in CELLS:
            idx = self.cal[self.groups["joint"][self.cal] == f"{k}/{g}"]
            for high, tag in [(False, "low"), (True, "high")]:
                part = idx[self.high[idx] == high]
                result["calibration"][f"K{k}/{g}/{tag}"] = {
                    "n": len(part),
                    "retrieved": int(self.truth[part].sum()),
                }
        return result

    def analyze(self, n_boot=REPLICATES):
        if n_boot < 1:
            raise ValueError("expected positive bootstrap count")
        p = Probs.from_logits([r["logits"] for r in self.rows])
        top = np.arange(p.p.shape[1]) == p.p.argmax(axis=1)[:, None]
        wrong = ~(self.truth & top).any(axis=1)
        slices = self.test_slices()
        raw = {"temperature": 1.0, "top1": self.summary(top[self.test], slices)}
        matrices = score_matrices(p)
        changes = {}
        decisions = {}
        for method, scores in matrices.items():
            sets = {}
            for rule in self.groups:
                table, q = self.calibrate(scores, rule)
                mask = prediction_sets(scores[self.test], p.mask[self.test], q)
                sets[rule] = mask
                raw[f"{method}/{rule}"] = {
                    "thresholds": table,
                    "metrics": self.summary(mask, slices),
                }
            changes[method] = switches(self, sets, slices)
            decisions[method] = sets["K_gap"]
            if method == "lac":
                attribution = decompose(self, top, sets["pool"], slices)
        return {
            "design": self.design(),
            "raw": raw,
            "raps": {"lambda": RAPS_PENALTY, "k_reg": 1},
            "K20": bootstrap(self, matrices, n_boot),
            "transitions": changes,
            "attribution": attribution,
            "ranking": matched_ranking(self, p, wrong, decisions),
            "risk": risk_audit(self, p, wrong),
        }


def draw_weights(labels, n_boot, rng):
    """Integer request multiplicities retaining the observed quota in each relation."""
    result = np.ones((len(labels), n_boot + 1), dtype=np.int32)
    for relation in np.unique(labels):
        idx = np.flatnonzero(labels == relation)
        n = len(idx)
        draw = rng.integers(n, size=(n_boot, n)) + np.arange(n_boot)[:, None] * n
        result[idx, 1:] = np.bincount(draw.ravel(), minlength=n * n_boot).reshape(n_boot, n).T
    return result


def paired_weights(panel, n_boot, cluster_relations=False):
    """Column zero is the observed sample. Both retrieval methods share test weights."""
    cal_labels = panel.relations[panel.cal]
    test = panel.test[panel.k[panel.test] == 20].reshape(-1, len(GENERATORS))
    test_labels = panel.relations[test[:, 0]]
    if not cluster_relations:
        rng = np.random.default_rng([SEED, 2])
        return draw_weights(cal_labels, n_boot, rng), draw_weights(test_labels, n_boot, rng)
    # Sensitivity only: the same relation multiplicity applies to both roles.
    rng = np.random.default_rng([SEED, 3])
    catalog = np.unique(np.r_[cal_labels, test_labels])
    weights = draw_weights(np.zeros(len(catalog)), n_boot, rng)
    return weights[np.searchsorted(catalog, cal_labels)], weights[
        np.searchsorted(catalog, test_labels)
    ]


def resampled_thresholds(values, weights):
    """Conformal order statistic for each bootstrap column, alpha fixed at 0.1."""
    if not len(values):
        return np.full(weights.shape[1], np.inf)
    order = np.argsort(values)
    ranks = np.cumsum(weights[order], axis=0, dtype=np.int32)
    required = (9 * (ranks[-1] + 1) + 9) // 10
    cut = values[order[(ranks >= required).argmax(axis=0)]]
    return np.where(required <= ranks[-1], cut, np.inf)


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def estimates(counts):
    # Axes: high/low group, type of count, observed value and bootstrap samples.
    n, h, c, a, w, miss = counts.sum(axis=0)
    by_gap = ratio(counts[:, 2], counts[:, 1])
    return {
        "recall": ratio(h, n),
        "coverage": ratio(c, n),
        "coverage_if_retrieved": ratio(c, h),
        "automation": ratio(a, n),
        "selective_risk": ratio(w, a),
        "wrong_per_1000": 1000 * ratio(w, n),
        "wrong_missing_per_1000": 1000 * ratio(miss, n),
        "low_if_retrieved": by_gap[0],
        "high_if_retrieved": by_gap[1],
        "high_minus_low_if_retrieved": by_gap[1] - by_gap[0],
        "high_minus_low_total": ratio(counts[1, 2], counts[1, 0])
        - ratio(counts[0, 2], counts[0, 0]),
    }


def bootstrap_rule(panel, scores, rule, weights):
    """Re-estimate hit-only thresholds while retaining all misses in test denominators."""
    a, b = weights
    found = panel.truth.any(axis=1)
    gold = np.full(len(scores), np.inf)
    gold[found] = scores[panel.truth]
    strata = panel.groups[rule]
    cal = panel.cal
    test = panel.test[panel.k[panel.test] == 20].reshape(-1, len(GENERATORS))
    first, second = np.sort(scores, axis=1)[:, :2].T
    cut = {}
    for g in np.unique(strata[test]):
        use = found[cal] & (strata[cal] == g)
        cut[g] = resampled_thresholds(gold[cal[use]], a[use])
    total = np.zeros((len(GENERATORS), 2, 6, a.shape[1]), dtype=np.int64)
    for j in range(len(GENERATORS)):
        for h in (0, 1):
            ix = np.flatnonzero(panel.high[test[:, j]] == h)
            if not len(ix):
                continue
            rows = test[ix, j]
            # Each source × gap slice has one cutoff under pool, K or K_gap.
            q = cut[strata[rows[0]]]
            covered = found[rows, None] & (gold[rows, None] <= q)
            accepted = (first[rows, None] <= q) & (second[rows, None] > q)
            w = b[ix]
            total[j, h, 0] = w.sum(axis=0)
            total[j, h, 1] = w[found[rows]].sum(axis=0)
            for k, events in enumerate(
                (covered, accepted, accepted & ~covered, accepted & ~found[rows, None]), start=2
            ):
                total[j, h, k] = np.einsum("ij,ij->j", w, events, dtype=np.int64)
    return dict(
        both=estimates(total.sum(axis=0)),
        **{g: estimates(total[j]) for j, g in enumerate(GENERATORS)},
    )


def bootstrap(panel, matrices, n_boot):
    result = {"replicates": n_boot, "unit": "request_within_relation"}
    weights = paired_weights(panel, n_boot)
    for method, scores in matrices.items():
        by_rule = {
            name: bootstrap_rule(panel, scores, name, weights) for name in ("pool", "K", "K_gap")
        }
        result[method] = {}
        for source in ("both", *GENERATORS):
            estimates_by_rule = {rule: value[source] for rule, value in by_rule.items()}
            for before, after in [("pool", "K"), ("K", "K_gap"), ("pool", "K_gap")]:
                estimates_by_rule[f"{after}_minus_{before}"] = {
                    k: v - estimates_by_rule[before][k] for k, v in estimates_by_rule[after].items()
                }
            result[method][source] = {
                rule: {key: intervals(x[0], x[1:]) for key, x in metrics.items()}
                for rule, metrics in estimates_by_rule.items()
            }
    sensitivity = bootstrap_rule(
        panel, matrices["lac"], "pool", paired_weights(panel, n_boot, True)
    )
    result["relation_sensitivity"] = {}
    for source, stats in sensitivity.items():
        gaps = stats["high_minus_low_if_retrieved"]
        result["relation_sensitivity"][source] = intervals(gaps[0], gaps[1:])
    return result


def primary_result(model, summary):
    effect = summary["lac"]["both"]["pool"]["high_minus_low_if_retrieved"]
    if model not in PRIMARY_MODELS or summary["replicates"] != REPLICATES:
        status = "descriptive"
    elif effect["estimate"] is None or effect["defined"] != REPLICATES:
        status = "insufficient_or_undefined"
    elif effect["ci97_5"][0] > 0.03:
        status = "confirmed"
    else:
        status = "not_confirmed"
    return {**effect, "margin": 0.03, "status": status}


def switches(panel, sets, slices):
    """Summarize transitions on the same lists. Only singleton sets are accepted."""
    truth = panel.truth[panel.test]
    found = truth.any(axis=1)
    result = {}
    for before, after in (("pool", "K"), ("K", "K_gap"), ("pool", "K_gap")):
        old, new = sets[before], sets[after]
        a, b = old.sum(axis=1), new.sum(axis=1)
        if ((a == 1) & (b == 1) & (old.argmax(axis=1) != new.argmax(axis=1))).any():
            raise ValueError("the label changed on retained singletons")
        events = {
            "added_empty": (a == 0) & (b == 1),
            "added_multi": (a > 1) & (b == 1),
            "removed_empty": (a == 1) & (b == 0),
            "removed_multi": (a == 1) & (b > 1),
            "retained": (a == 1) & (b == 1),
        }
        added = (b == 1) & (a != 1)
        removed = (a == 1) & (b != 1)
        events.update(added=added, removed=removed)
        correct = ((old & truth).any(axis=1) & (a == 1)) | ((new & truth).any(axis=1) & (b == 1))
        output = {}
        for name, ids in slices.items():
            counts = {}
            for key, mask in events.items():
                selected = ids[mask[ids]]
                right = int(correct[selected].sum())
                counts[key] = dict(
                    total=len(selected),
                    correct=right,
                    wrong=len(selected) - right,
                    misses=int((~found[selected]).sum()),
                )
            counts["delta"] = {
                key: counts["added"][key] - counts["removed"][key] for key in counts["added"]
            }
            output[name] = counts
        result[f"{after}_minus_{before}"] = output
    return result


def decompose(panel, top, pooled, slices):
    """Pooled LAC coverage on hits = top-1 accuracy − lost correct + rescued errors."""
    truth = panel.truth[panel.test]
    present = truth.any(axis=1)
    right = (top[panel.test] & truth).any(axis=1)
    covered = (pooled & truth).any(axis=1)
    empty = ~pooled.any(axis=1)
    if np.any(right & ~covered & ~empty):
        raise ValueError("pooled LAC dropped a correct top option from a nonempty set")
    events = {
        "top1": right,
        "empty_correct": right & empty,
        "rescued": covered & ~right,
        "covered": covered,
    }
    output = {}
    for name, indices in slices.items():
        hits = indices[present[indices]]
        counts = {k: int(mask[hits].sum()) for k, mask in events.items()}
        output[name] = {
            "hits": len(hits),
            **counts,
            "rates": {k: v / len(hits) if len(hits) else None for k, v in counts.items()},
        }
    for source in ["K20", *(f"K20/{g}" for g in GENERATORS)]:
        lo, hi = (output.get(f"{source}/{group}", {}) for group in ("low", "high"))
        if lo.get("hits") and hi.get("hits"):
            output[f"{source}/difference"] = {
                key: (hi["rates"][key] - lo["rates"][key]) * (-1 if key == "empty_correct" else 1)
                for key in events
            }
    return output


def decision_summary(accepted, wrong, miss):
    n = len(accepted)
    a = int(accepted.sum())
    w = int((accepted & wrong).sum())
    return {
        "n": n,
        "accepted": a,
        "deferred": n - a,
        "wrong": w,
        "accepted_misses": int((accepted & miss).sum()),
        "automation": a / n if n else None,
        "selective_risk": w / a if a else None,
        "wrong_per_1000": 1000 * w / n if n else None,
    }


def risk_audit(panel, probs, wrong):
    """Exploratory iid-binomial benchmark on one assigned risk list per request."""
    risk = panel.risk
    peak = probs.p.max(axis=1)
    miss = ~panel.truth.any(axis=1)
    cutoff = DELTA / RISK_FAMILY
    curve = []
    selected = {str(t): None for t in TARGETS}
    for t in GRID:
        point = decision_summary(peak[risk] >= t, wrong[risk], miss[risk])
        a, w = point["accepted"], point["wrong"]
        p = {str(goal): float(binom.cdf(w, a, goal)) if a else 1.0 for goal in TARGETS}
        for goal, value in p.items():
            if value <= cutoff and selected[goal] is None:
                selected[goal] = t
        curve.append(
            {**point, "threshold": t, "p_iid": p, "upper_risk_iid": upper_error(w, a, cutoff)}
        )
    choices = {}
    for goal, t in selected.items():
        accept = peak >= t if t is not None else np.zeros(len(peak), dtype=bool)
        test = {}
        for key, sub in panel.test_slices().items():
            ix = panel.test[sub]
            test[key] = decision_summary(accept[ix], wrong[ix], miss[ix])
        choices[goal] = {"threshold": t, "test": test}
    return {
        "family_size": RISK_FAMILY,
        "cutoff": cutoff,
        "curve": curve,
        "selected": choices,
        "interpretation": "illustrative_iid_test_on_class_balanced_roles",
    }


def signed_error_ranking(panel, probs, wrong):
    """Confidence from logit margin and the model winner's signed retrieval margin."""
    x = []
    for row, pred in zip(panel.rows, probs.p.argmax(axis=1), strict=True):
        z = row["logits"]
        margin = z[pred] - max(v for j, v in enumerate(z) if j != pred)
        ranks = row["ranked_options"]
        t = row["retrieval_scores"]
        idx = ranks.index(row["options"][pred])
        x.append((margin, t[idx] - (t[1] if idx == 0 else t[0])))
    x = np.asarray(x)
    fit = panel.fit
    center = x[fit].mean(axis=0)
    scale = x[fit].std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - center) / scale])
    design, labels = z[fit], wrong[fit].astype(float)
    if np.unique(labels).size != 2:
        return None, {"undefined": "only_one_fitting_outcome"}

    def objective(beta):
        logits = design @ beta
        penalty = beta.copy()
        penalty[0] = 0
        loss = (np.logaddexp(0.0, logits) - labels * logits).sum() / len(CELLS)
        gradient = design.T @ (expit(logits) - labels) / len(CELLS)
        return loss + 0.5 * penalty @ penalty, gradient + penalty

    fit_model = minimize(
        objective,
        np.zeros(3),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500},
    )
    if not fit_model.success:
        raise ValueError(fit_model.message)
    coefficients = dict(center=center.tolist(), scale=scale.tolist(), beta=fit_model.x.tolist())
    return -(z @ fit_model.x), coefficients


def matched_ranking(panel, probs, wrong, decisions):
    """Compare top-1 selectors with K=20 grouped singletons at the same decision count."""
    test20 = panel.k[panel.test] == 20
    ids = panel.test[test20]
    miss = ~panel.truth[ids].any(axis=1)
    source = panel.groups["generator"][ids]
    pools = {g: np.flatnonzero(source == g) for g in GENERATORS}
    all_ids = np.arange(len(ids))
    ties = np.array(
        [hashlib.sha256(f"{SEED}/{panel.rows[i]['item_id']}".encode()).hexdigest() for i in ids]
    )
    signed, coefficients = signed_error_ranking(panel, probs, wrong)
    rankings = {"max_p": probs.p.max(axis=1)}
    if signed is not None:
        rankings["lr_signed"] = signed
    result = {"fit": coefficients}

    def summarize(mask, error):
        return {
            key: decision_summary(mask[ix], error[ix], miss[ix])
            for key, ix in {"both": all_ids, **pools}.items()
        }

    for method, grouped in decisions.items():
        mask = grouped[test20]
        reference = mask.sum(axis=1) == 1
        result[method] = {"K_gap": summarize(reference, ~(mask & panel.truth[ids]).any(axis=1))}
        for strategy, partitions in [("shared", [all_ids]), ("per_retriever", pools.values())]:
            out = {}
            for ranker, scores in rankings.items():
                selected = np.zeros(len(ids), dtype=bool)
                for part in partitions:
                    n = int(reference[part].sum())
                    order = np.lexsort((ties[part], -scores[ids[part]]))
                    selected[part[order[:n]]] = True
                out[ranker] = summarize(selected, wrong[ids])
            result[method][strategy] = out
    return result
