"""Fixed MASSIVE en-US selective-risk protocol. Requires completed local logits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from cdm.analysis.massive import ROSTER as REQUESTS
from cdm.analysis.massive import SEED, MassivePanel, load_scored, load_workers
from cdm.analysis.risk import ALPHA, CELLS, DELTA, GRID, TARGETS, match_threshold, upper_error
from cdm.conformal.calibrate import conformal_quantile, prediction_sets
from cdm.conformal.scores import Probs, label_scores
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen3.8-27b", "clef", "kev-27b", "glide-27b", "laya-421m")
FAMILY = len(MODELS) * len(GRID) * len(TARGETS)
CUTOFF = DELTA / FAMILY


def summarize(accepted, wrong, miss):
    n = int(accepted.sum())
    errors = int((accepted & wrong).sum())
    return {
        "lists": len(accepted),
        "accepted": n,
        "deferred": len(accepted) - n,
        "retrieval_misses": int(miss.sum()),
        "accepted_misses": int((accepted & miss).sum()),
        "errors": errors,
        "automation": n / len(accepted) if len(accepted) else None,
        "risk": errors / n if n else None,
        "risk_undefined_reason": None if n else "no_acceptances",
    }


def select(confidence, wrong, miss):
    """Use only the one-list-per-request risk partition for the 300 fixed tests."""
    curve = []
    selected = {str(r): None for r in TARGETS}
    for t in GRID:
        result = summarize(confidence >= t, wrong, miss)
        n, e = result["accepted"], result["errors"]
        p = {str(r): float(binom.cdf(e, n, r)) if n else 1.0 for r in TARGETS}
        curve.append(
            {**result, "threshold": t, "p_iid": p, "upper_risk_iid": upper_error(e, n, CUTOFF)}
        )
        for target, value in p.items():
            if value <= CUTOFF and selected[target] is None:
                selected[target] = t
    return curve, selected


def percentiles(values):
    defined = values[np.isfinite(values)]
    return {
        "defined": len(defined),
        "p025_p975": np.quantile(defined, [0.025, 0.975]).tolist() if len(defined) else None,
    }


def cluster_sensitivity(cluster, accepted, wrong, repeats):
    """Resample workers on test, never individual variants. All thresholds are fixed."""
    n = 1 + int(cluster.max())
    draws = np.random.default_rng([SEED, 4]).integers(n, size=(repeats, n))
    total = np.bincount(cluster)[draws].sum(axis=1)
    count = np.bincount(cluster[accepted], minlength=n)[draws].sum(axis=1)
    errors = np.bincount(cluster[accepted & wrong], minlength=n)[draws].sum(axis=1)
    risk = np.divide(errors, count, out=np.full(repeats, np.nan), where=count > 0)
    return {
        "workers": n,
        "repeats": repeats,
        "automation": percentiles(count / total),
        "risk": percentiles(risk),
    }


def evaluate(rows, workers, repeats=2000):
    """Call after checking the MASSIVE manifest. No test tuning, no filtering missed labels."""
    panel = MassivePanel.create(rows, workers)
    rows = panel.rows
    prob = Probs.from_logits([r["logits"] for r in rows])
    peak, prediction = prob.p.max(axis=1), prob.p.argmax(axis=1)
    gold = np.array([r["gold_idx"] for r in rows], dtype=object)
    miss = np.array([y is None for y in gold])
    roles = np.array([r["split"] for r in rows])
    ids = np.array([r["base_id"] for r in rows])
    authors = panel.workers
    cell = np.array([CELLS.index((r["K"], r["composition"])) for r in rows])
    parts = {s: np.flatnonzero(roles == s) for s in REQUESTS}
    worker_sets = {s: set(authors[ix]) for s, ix in parts.items()}
    fit, cal, risk, test = (parts[s] for s in ("fit", "cal", "risk", "test"))
    wrong = prediction != gold
    risk_curve, selected = select(peak[risk], wrong[risk], miss[risk])
    test_peak, test_wrong, test_miss = peak[test], wrong[test], miss[test]
    _, clusters = np.unique(authors[test], return_inverse=True)
    novel = ~np.isin(authors[test], list(worker_sets["risk"]))

    def test_summary(accept, error):
        by_cell = {}
        for j, (k, g) in enumerate(CELLS):
            m = cell[test] == j
            by_cell[f"{g}/{k}"] = summarize(accept[m], error[m], test_miss[m])
        return {
            **summarize(accept, error, test_miss),
            "requests": len(test) // 6,
            "by_cell": by_cell,
            "workers_absent_from_risk": summarize(accept[novel], error[novel], test_miss[novel]),
            "fixed_policy_worker_bootstrap": cluster_sensitivity(clusters, accept, error, repeats),
        }

    def max_p(threshold):
        accept = test_peak >= threshold if threshold is not None else np.zeros(len(test), bool)
        return test_summary(accept, test_wrong)

    # All risk hypotheses have been tested. Matching uses separate fit and cal roles.
    comparisons = {}
    hits = cal[~miss[cal]]
    for method in ("lac", "aps"):
        scores = label_scores(method, prob, np.random.default_rng([SEED, 1]))
        q = conformal_quantile(scores[hits, gold[hits].astype(int)], ALPHA)
        sets = prediction_sets(scores, prob.mask, q)
        single = sets.sum(axis=1) == 1
        fit_n = int(single[fit].sum())
        matched = match_threshold(peak[fit], fit_n)
        comparisons[method] = {
            "cal_hits": len(hits),
            "cal_lists": len(cal),
            "q": q if np.isfinite(q) else None,
            "full_by_default": not np.isfinite(q),
            "fit_lists": len(fit),
            "fit_singletons": fit_n,
            "max_p_threshold": matched,
            "fit_max_p_acceptances": int((peak[fit] >= matched).sum())
            if matched is not None
            else 0,
            "test_singleton": test_summary(single[test], sets[test].argmax(axis=1) != gold[test]),
            "test_matched_max_p": max_p(matched),
        }
    return {
        "requests": {s: len(set(ids[ix])) for s, ix in parts.items()},
        "worker_overlap": {
            s: {t: len(a & b) for t, b in worker_sets.items()} for s, a in worker_sets.items()
        },
        "risk_curve": risk_curve,
        "ltt": {
            goal: {
                "threshold": t,
                "status": "passes_iid_test" if t is not None else "no_passing_threshold",
                "test": max_p(t),
            }
            for goal, t in selected.items()
        },
        "test_curve": [
            {"threshold": t, **summarize(test_peak >= t, test_wrong, test_miss)} for t in GRID
        ],
        "singleton_comparison": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--logit-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("provide each model only once")

    source = ROOT / "artifacts/lists/massive_v1.jsonl.gz"
    rows = list(read_rows(source))
    workers = load_workers()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "dataset": "massive_v1",
        "lists_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seed": SEED,
        "set_alpha": ALPHA,
        "temperature": 1,
        "risk_targets": TARGETS,
        "max_p_grid": GRID,
        "family_models": MODELS,
        "family_delta": DELTA,
        "family_size": FAMILY,
        "bonferroni_cutoff": CUTOFF,
        "interpretation": "Illustrative IID tests. Workers overlap across roles. "
        "The test worker bootstrap holds thresholds fixed.",
    }
    for model in args.models:
        run = args.logit_dir / f"{model}" / "massive_v1"
        scored = load_scored(rows, run, model)
        report = {
            "model": model,
            "protocol": protocol,
            "manifest_sha256": hashlib.sha256((run / "run.json").read_bytes()).hexdigest(),
            **evaluate(scored, workers),
        }
        if report["requests"] != REQUESTS:
            raise ValueError("unexpected MASSIVE role counts")
        target = args.out_dir / f"massive-risk-{model}.json"
        data = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if target.exists() and target.read_text() != data:
            raise FileExistsError(f"refusing to overwrite {target}")
        target.write_text(data)
        print(target)


if __name__ == "__main__":
    main()
