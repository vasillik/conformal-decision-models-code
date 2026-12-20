"""Exploratory replay. Test singleton costs and selective risk on assigned audit lists."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cdm.analysis import massive, retrieval
from cdm.analysis.decision_audit import (
    ErrorModel,
    error_features,
    gate_grid,
    paired_cost,
    strata,
    thresholds,
)
from cdm.conformal.scores import Probs
from cdm.models.request import read_rows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/method"
MODELS = ("clef", "qwen3.8-27b", "glide-27b", "kev-27b", "laya-421m", "karpo-31b")
COST_FAMILY = 108
RISK_FAMILY = 2160
REPS = 2000


def path_for(model, ds):
    return ROOT / "results/logits" / model / ds


def panels(model):
    for ds in ["massive_v1", "retrieval_v1"]:
        path = path_for(model, ds)
        rows = list(read_rows(ROOT / f"artifacts/lists/{ds}.jsonl.gz"))
        if ds == "massive_v1":
            records = massive.load_scored(rows, path, model)
            yield massive.MassivePanel.create(records, massive.load_workers())
        else:
            records = retrieval.load_scored(rows, path, model)
            for name in retrieval.DATASETS:
                yield retrieval.Panel.create(records, name)


def split(panel):
    if panel.dataset == "massive":
        audit = np.array([i for i, r in enumerate(panel.rows) if r["split"] == "risk"])
        cal = panel.cal
    else:
        rng = np.random.default_rng([20261228, retrieval.DATASETS.index(panel.dataset)])
        cal, audit = np.array_split(rng.permutation(panel.cal), 2)
    ids = np.array([r["base_id"] for r in panel.rows])
    roles = [set(ids[x]) for x in (panel.fit, cal, audit, panel.test)]
    if (
        len(cal) != len(roles[1])
        or len(audit) != len(roles[2])
        or sum(map(len, roles)) != len(set.union(*roles))
    ):
        raise ValueError("Invalid roles")
    return cal, audit


def count(ok, wrong, found):
    n = int(ok.sum())
    errors = int((ok & wrong).sum())
    return dict(
        n=len(ok),
        routed=n,
        wrong=errors,
        misses_accepted=int((ok & ~found).sum()),
        automation=n / len(ok),
        selective_error=errors / n if n else None,
        errors_per_1000=1000 * errors / len(ok),
    )


def rule_stats(cal, test, group, gold, ranked, wrong):
    cut, _ = thresholds(gold, group, cal, test)
    valid = np.isfinite(gold[test])
    coverage = (gold[test] <= cut) & valid
    one = (ranked[test, 0] <= cut) & (ranked[test, 1] > cut)
    return dict(
        hit_coverage=float(coverage.sum() / valid.sum()),
        coverage=float(coverage.mean()),
        automation=float(one.mean()),
        errors_per_1000=float(1000 * (one & wrong[test]).mean()),
    )


def intervals(panel, groups, gold, ranked, wrong, ref, reps):
    test = panel.test[panel.k[panel.test] == 20].reshape(-1, 2)

    def estimate(cal, sample):
        return {
            key: rule_stats(cal, sample.ravel(), group, gold, ranked, wrong)
            for key, group in groups.items()
        }

    obs = estimate(panel.cal, test)
    sims = defaultdict(list)
    for cal, sample in massive.paired_samples(panel.cal, test, panel.workers, reps, "worker"):
        stats = estimate(cal, sample)
        for key, row in stats.items():
            for field, value in row.items():
                sims[key, field].append(value)
    for key in ["pool", "K_gap"]:
        for field in ("coverage", "automation"):
            arr = np.array(sims[key, field])
            old = ref["K20"]["worker"][key][field]
            if reps == 2000:
                np.testing.assert_allclose(
                    [obs[key][field], *np.quantile(arr, [0.025, 0.975])],
                    [old["estimate"], *old["ci95"]],
                    atol=1e-12,
                    rtol=0,
                )
    for key, control in [
        ("learned_full", "K_gap"),
        ("learned_full", "learned_conf"),
        ("learned_full", "pool"),
    ]:
        for field, value in obs[key].items():
            draw = np.subtract(sims[key, field], sims[control, field])
            lo, hi = np.quantile(draw, [0.025, 0.975])
            yield dict(
                rule=key,
                reference=control,
                metric=field,
                difference=value - obs[control][field],
                lo95=lo,
                hi95=hi,
                draws=reps,
            )


def run_panel(model, panel, out, reps):
    label = dict(model=model, dataset=panel.dataset)

    def record(table, row):
        out[table].append({**label, **row})

    fit = panel.fit
    cal, audit = split(panel)
    test = panel.test
    p = Probs.from_logits([r["logits"] for r in panel.rows])
    source = np.array([r["composition"] for r in panel.rows])
    inputs = np.array([r["retrieval_scores"][:2] for r in panel.rows])
    wrong = ~panel.truth[np.arange(len(panel.rows)), p.p.argmax(axis=1)]
    found = panel.truth.any(axis=1)
    scores = np.where(p.mask, 1 - p.p, np.inf)
    ranked = np.sort(scores, axis=1)
    gold = np.full(len(panel.rows), np.inf)
    gold[found] = scores[panel.truth]
    ratings = {"one_minus_max": ranked[:, 0]}
    groups = {
        "pool": np.zeros(len(panel.k), dtype=int),
        "K_gap": np.unique(panel.groups["K_gap"], return_inverse=True)[1],
    }
    fields = error_features(p.p, panel.k, inputs, source == "bge")
    for name, x in zip(("learned_conf", "learned_full"), fields, strict=True):
        learner = ErrorModel.train(x[fit], wrong[fit])
        ratings[name] = learner.predict(x)
        groups[name] = strata(ratings[name], panel.k, fit)
        record(
            "fit",
            dict(
                rule=name,
                n_fit=len(fit),
                cal_primary=len(panel.cal),
                cal_policy=len(cal),
                risk=len(audit),
                test=len(test),
                brier=float(np.square(ratings[name][test] - wrong[test]).mean()),
                fit_error=float(wrong[fit].mean()),
            ),
        )
    policies = {}
    for name, group in groups.items():
        cuts, _ = thresholds(gold, group, panel.cal, test)
        sets = (scores[test] <= cuts[:, None]) & p.mask[test]
        for size in (0, 20):
            use = np.ones(len(test), dtype=bool) if not size else panel.k[test] == size
            stats = retrieval.metrics(panel.truth[test][use], sets[use], panel.k[test][use])
            keep = [
                "n",
                "retrieved",
                "covered",
                "accepted",
                "wrong_singleton",
                "accepted_without_gold",
                "empty",
                "full",
                "mean_size",
                "coverage",
                "coverage_if_retrieved",
                "automation",
                "selective_risk",
            ]
            record("sets", dict(rule=name, K=size or "all", **{k: stats[k] for k in keep}))
        cut, _ = thresholds(gold, group, cal, np.arange(len(gold)))
        policies[name] = (ranked[:, 0] <= cut) & (ranked[:, 1] > cut)
    for name, policy in policies.items():
        if name == "pool":
            continue
        for g in retrieval.GENERATORS:
            take = audit[source[audit] == g]
            r = paired_cost(policies["pool"][take], policy[take], wrong[take], 0.05 / COST_FAMILY)
            record("changes", dict(rule=name, source=g, **r))
    for variant in [
        "one_minus_max",
        "learned_conf",
        "learned_full",
        "pool",
        "K_gap",
        "learned_full_set",
    ]:
        rating = ratings.get(variant, ratings["learned_full"])
        eligible = (
            np.ones(len(wrong), dtype=bool)
            if variant in ratings
            else policies[variant.removesuffix("_set")]
        )
        for target in (0.05, 0.1):
            accepted, decile, tests = gate_grid(
                rating, eligible, fit, audit, wrong, target, 0.05 / RISK_FAMILY
            )
            for trial in tests:
                record("trials", dict(rule=variant, target=target, **trial))
            record(
                "gates",
                dict(
                    rule=variant,
                    target=target,
                    chosen=decile,
                    **count(accepted[test], wrong[test], found[test]),
                ),
            )
    if panel.dataset == "massive":
        ref = json.loads((ROOT / f"results/massive/{model}.json").read_text())
        for row in intervals(panel, groups, gold, ranked, wrong, ref, reps):
            record("intervals", row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.out.resolve() == OUT.resolve():
        parser.error("Pass a separate --out for smoke mode")
    tables = defaultdict(list)
    for model in MODELS[:1] if args.smoke else MODELS:
        for panel in panels(model):
            print(model, panel.dataset, flush=True)
            run_panel(model, panel, tables, 10 if args.smoke else REPS)
    if not args.smoke and (
        len(tables["trials"]) != RISK_FAMILY or len(tables["changes"]) != COST_FAMILY
    ):
        raise ValueError("Test family changed")
    args.out.mkdir(exist_ok=True, parents=True)
    for key, rows in tables.items():
        with (args.out / f"{key}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
