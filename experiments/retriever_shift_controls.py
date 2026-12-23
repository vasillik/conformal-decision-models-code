"""Paired changes when fixing the test support and the definition of difficulty.

All four audits use the original MASSIVE K-gap policy. No threshold depends on
the new definition of the evaluation groups or on held-out list membership.
"""

import csv

import numpy as np
import pyarrow as pa

from cdm.conformal.scores import Probs, label_scores
from retriever_shift import (
    GENERATORS,
    MODELS,
    OUT,
    REPS,
    ROOT,
    difficulty,
    paired_test,
    panel_data,
    quantiles,
    ratio,
    read_rows,
    resampling,
    write,
)


def recalibrate(panel, train_w, high, truth):
    idx = panel.cal
    return np.stack(
        [
            quantiles(truth[idx], train_w, (panel.k[idx] == 20) & (high[idx] == flag))
            for flag in (False, True)
        ]
    )


def controls(panel, test, scores, train_w, test_w):
    high, _, shared, _, _ = difficulty(panel, test)
    gold = np.full(len(scores), np.inf)
    found = panel.truth.any(axis=1)
    gold[found] = scores[panel.truth]
    dual = found[test].all(axis=1)
    q = recalibrate(panel, train_w, high, gold)
    result = {}
    for j, g in enumerate(GENERATORS):
        ids = test[:, j]
        recovered = found[ids] & (gold[ids] <= q.T[:, high[ids].astype(int)])
        for scope, keep, upper in (
            ("all", np.ones(len(ids), bool), high[ids]),
            ("both_hit", dual, high[ids]),
            ("same_group_all", np.ones(len(ids), bool), shared),
            ("same_group_both_hit", dual, shared),
        ):
            values = []
            for level in (upper, ~upper):
                select = keep & level
                w = test_w * select
                n = w.sum(1)
                hits = w[:, found[ids]].sum(1)
                covered = np.einsum("ij,ij->i", w, recovered, dtype=np.int32)
                values.append(np.stack([ratio(covered, hits), ratio(covered, n)], axis=1))
            result[scope, g] = values[0] - values[1]
    for scope in ("all", "both_hit", "same_group_all", "same_group_both_hit"):
        result[scope, "tfidf_minus_bge"] = result[scope, "tfidf"] - result[scope, "bge"]
    for a, b in (
        ("both_hit", "all"),
        ("same_group_both_hit", "both_hit"),
        ("same_group_all", "all"),
    ):
        result[a + "_minus_" + b, "tfidf_minus_bge"] = (
            result[a, "tfidf_minus_bge"] - result[b, "tfidf_minus_bge"]
        )
    return result


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    rows = list(read_rows(ROOT / "artifacts/lists/massive_v1.jsonl.gz"))
    with (OUT / "contrasts.csv").open(newline="") as stream:
        reference = list(csv.DictReader(stream))
    records = []
    for model in MODELS:
        print(model, flush=True)
        panel, _, seed = panel_data(model, "massive", rows)
        test = paired_test(panel)
        w, v = resampling(panel, test)
        workers = np.unique(panel.workers[np.r_[panel.cal, test[:, 0]]])
        w = np.vstack([w, panel.workers[panel.cal] != workers[:, None]])
        v = np.vstack([v, panel.workers[test[:, 0]] != workers[:, None]])
        probs = Probs.from_logits([r["logits"] for r in panel.rows])
        for method in ["lac", "aps"]:
            scores = label_scores(method, probs, np.random.default_rng(seed))
            data = controls(panel, test, scores, w, v)
            for (scope, group), stats in data.items():
                ref = next(
                    (
                        r
                        for r in reference
                        if r["dataset"] == "massive"
                        and r["model"] == model
                        and r["score"] == method
                        and r["scope"] == scope
                        and r["rule"] == "K_gap"
                    ),
                    None,
                )
                for key, x in zip(("gap", "end_gap"), stats.T, strict=True):
                    if not np.isfinite(x).all():
                        raise ValueError(f"{scope}: empty audit group")
                    interval = np.quantile(x[1 : REPS + 1], [0.025, 0.975])
                    loo = x[REPS + 1 :]
                    if ref and group == "tfidf_minus_bge":
                        np.testing.assert_allclose(
                            [x[0], *interval],
                            [float(ref[key + post]) for post in ("", "_lo", "_hi")],
                            atol=1e-9,
                            rtol=0,
                        )
                    records.append(
                        dict(
                            model=model,
                            score=method,
                            scope=scope,
                            retriever=group,
                            metric=key,
                            estimate=x[0],
                            lo=interval[0],
                            hi=interval[1],
                            workers=len(workers),
                            loo_min=loo.min(),
                            loo_max=loo.max(),
                            max_abs_change=abs(loo - x[0]).max(),
                        )
                    )
    write("controls", records)


if __name__ == "__main__":
    main()
