"""Aggregate controls for the intent experiments. Requires only the standard library."""

import json


def read(source, relative):
    return json.loads((source / relative).read_text())


def bootstrap(source):
    checks = read(source, "paired/checks.json")
    for run, data in sorted(checks.items()):
        dataset, model = run.split("-", 1)
        fixed = data["fixed"]
        lower, upper = fixed["ci"]
        for name, point, lo, hi in zip(
            ("composition", "length", "composition_minus_length"),
            fixed["gaps"],
            lower,
            upper,
            strict=True,
        ):
            yield dict(
                dataset=dataset,
                model=model,
                contrast=name,
                estimate=point,
                lo95=lo,
                hi95=hi,
                draws=fixed["reps"],
            )


def laya(source):
    result = read(source, "replication/laya-controls.json")
    for dataset, corpus in result["corpora"].items():
        for arm, metrics in (
            ("original_rescore", corpus["original_rescore"]),
            ("permuted", corpus["order"]["all"]),
            ("nearest", corpus["content"]["nearest/original"]),
            ("masked", corpus["content"]["nearest/mask"]),
        ):
            names = (
                ("top1_changed", "aps/set_changed", "aps/singleton_changed", "aps/coverage_delta")
                if arm in ("original_rescore", "permuted")
                else ("probe_top1",)
            )
            for name in names:
                if arm == "original_rescore" and name == "aps/coverage_delta":
                    continue
                x = metrics["stats"][name]
                yield dict(
                    dataset=dataset,
                    arm=arm,
                    metric=name,
                    numerator=x["numerator"],
                    n=x["denominator"],
                    estimate=x["estimate"],
                    lo95=x["ci95"][0],
                    hi95=x["ci95"][1],
                )


def scaling(source):
    scaled = read(source, "replication/laya-temperature.json")
    for dataset in ("clinc150", "banking77", "massive"):
        original = (
            read(source, "massive/laya-421m.json")
            if dataset == "massive"
            else read(source, "retrieval/laya-421m-both.json")[dataset]
        )
        for k in (5, 10, 20):
            for rule in ("pool", "K"):
                for transform, temperature, rows in (
                    ("raw", 1.0, original["raw"][f"lac/{rule}"]["metrics"]),
                    ("scaled", scaled["temperatures"][str(k)], scaled[dataset][f"lac/{rule}"]),
                    (
                        "scaled_log_space",
                        scaled["temperatures"][str(k)],
                        scaled[dataset][f"stable_lac/{rule}"],
                    ),
                ):
                    row = rows[f"K{k}"]
                    yield dict(
                        dataset=dataset,
                        k=k,
                        rule=rule,
                        transform=transform,
                        temperature=temperature,
                        lists=row["n"],
                        hits=row["retrieved"],
                        covered=row["covered"],
                        full_sets=row["full"],
                        coverage_on_hits=row["coverage_if_retrieved"],
                    )


def allocation(source):
    for model, report in read(source, "replication/paper.json")["models"].items():
        for arm, (accepted, errors, misses) in report["decisions"].items():
            policy, retriever = arm.split("/")
            yield dict(
                model=model,
                policy=policy,
                retriever=retriever,
                accepted=accepted,
                wrong_on_hits=errors,
                accepted_misses=misses,
            )
