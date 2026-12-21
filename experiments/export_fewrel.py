"""Export aggregate coverage and retrieval tables from six FewRel reports."""

import csv
import json
from itertools import product

POLICIES = tuple(product(("lac", "aps", "raps"), ("pool", "K", "K_gap")))
PRIMARY = ("clef", "qwen3.8-27b")
MODELS = (*PRIMARY, "glide-27b", "kev-27b", "laya-421m", "karpo-31b")


def records(source):
    panel = None
    for model in MODELS:
        report = json.loads((source / f"{model}.json").read_text())
        if report["model"] != model or report["K20"]["replicates"] != 2000:
            raise ValueError(f"{model} requires a complete FewRel run")
        if panel is None:
            panel = report["input_sha256"]
        if report["input_sha256"] != panel:
            raise ValueError("The six models must use identical candidate lists")
        for method, rule in POLICIES:
            metrics = report["raw"][f"{method}/{rule}"]["metrics"]
            all_lists, high, low = (metrics[k] for k in ("K20", "K20/high", "K20/low"))
            for key in ("n", "covered", "retrieved", "accepted", "wrong_singleton"):
                if high[key] + low[key] != all_lists[key]:
                    raise ValueError(f"{model} has inconsistent {key} totals")
            gap = report["K20"][method]["both"][rule]["high_minus_low_if_retrieved"]
            primary = model in PRIMARY and (method, rule) == ("lac", "pool")
            if gap["defined"] != 2000 or all_lists["n"] != 5888:
                raise ValueError(f"Incomplete {model} {method}/{rule} comparison")
            lo, hi = gap["ci97_5" if primary else "ci95"]
            yield dict(
                model=model,
                method=method,
                rule=rule,
                scope="K20",
                n=all_lists["n"],
                hits=all_lists["retrieved"],
                covered=all_lists["covered"],
                coverage_on_hits=all_lists["coverage_if_retrieved"],
                coverage_total=all_lists["coverage"],
                accepted=all_lists["accepted"],
                wrong_automatic=all_lists["wrong_singleton"],
                accepted_misses=all_lists["accepted_without_gold"],
                selective_risk=all_lists["selective_risk"],
                mean_size=all_lists["mean_size"],
                high_hits=high["retrieved"],
                high_covered=high["covered"],
                low_hits=low["retrieved"],
                low_covered=low["covered"],
                gap_pp=100 * gap["estimate"],
                interval_pct=97.5 if primary else 95,
                gap_lo_pp=100 * lo,
                gap_hi_pp=100 * hi,
            )


def retrieval_counts(source):
    """Report each retriever separately, including misses, for every list length."""
    fields = ("n", "retrieved", "covered", "accepted", "wrong_singleton", "mean_size")
    for model in MODELS:
        report = json.loads((source / f"{model}.json").read_text())
        for method, rule in POLICIES:
            data = report["raw"][f"{method}/{rule}"]
            for k in (5, 10, 20):
                for generator in ("tfidf", "bge"):
                    block = data["metrics"][f"K{k}/{generator}"]
                    yield dict(
                        model=model,
                        method=method,
                        rule=rule,
                        k=k,
                        retriever=generator,
                        **{key: block[key] for key in fields},
                    )


def quota_records(source):
    with (source / "quota.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))
