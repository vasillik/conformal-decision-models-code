"""Recompute the main comparisons from aggregate counts, or export a new run."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {
    "clef": "Clef",
    "qwen3.8-27b": "Qwen3.8-27B",
    "glide-27b": "GLiDE-27B",
    "kev-27b": "Kev-27B",
    "laya-421m": "Laya-421M",
    "karpo-31b": "Karpo-31B",
}
PRIMARY = {"clef", "qwen3.8-27b"}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(source, output):
    """Export a compact set of aggregate tables. No examples or model outputs."""
    output.mkdir(exist_ok=True, parents=True)
    records = []
    development = []
    for model in MODELS:
        report = json.loads((source / f"massive/{model}.json").read_text())
        if report["model"] != model or report["K20"]["replicates"] != 2000:
            raise ValueError(f"{model} requires the full MASSIVE evaluation")
        for rule in ("pool", "K_gap"):
            gap = report["K20"]["worker"][rule]["high_minus_low_if_retrieved"]
            primary = model in PRIMARY and rule == "pool"
            interval = gap["ci97_5" if primary else "ci95"]
            for group in ("high", "low"):
                m = report["raw"][f"lac/{rule}"]["metrics"][f"K20/{group}"]
                records.append(
                    dict(
                        model=model,
                        rule=rule,
                        group=group,
                        lists=m["n"],
                        hits=m["retrieved"],
                        covered=m["covered"],
                        accepted=m["accepted"],
                        wrong=m["wrong_singleton"],
                        accepted_misses=m["accepted_without_gold"],
                        gap_level=0.975 if primary else 0.95,
                        gap_low=interval[0],
                        gap_high=interval[1],
                    )
                )
        for ds in ("clinc150", "banking77"):
            pairs = json.loads((source / f"paired/{ds}-{model}.json").read_text())["results"]
            for score in ("lac", "aps"):
                for rule in ("pool", "K", "joint"):
                    block = pairs[f"{score}/{rule}"]
                    for j in range(6):
                        development.append(
                            dict(
                                dataset=ds,
                                model=model,
                                method=score,
                                rule=rule,
                                k=(5, 10, 20)[j // 2],
                                generator=("random", "nearest")[j % 2],
                                coverage=block["coverage"]["mean"][j],
                                mean_size=block["size"]["mean"][j],
                                automation=block["singleton"]["mean"][j],
                                risk=block["risk"]["mean"][j],
                            )
                        )
    write(output / "massive.csv", records)
    write(output / "controlled.csv", development)
    selections = [
        (
            "sets/metrics",
            "retrieval",
            lambda r: r["slice"] in ("K5", "K10", "K20") and r["rule"] in ("pool", "K", "K_gap"),
            "dataset model method rule slice "
            "n retrieved covered accepted wrong_singleton mean_size",
        ),
        (
            "economics/deltas",
            "decisions",
            lambda r: r["retriever"] == "both" and r["gap"] == "all",
            "dataset model score n wrong_before wrong_after "
            "deferred_before deferred_after delta_wrong_1000_lo delta_wrong_1000_hi",
        ),
        (
            "baselines/matched",
            "ranking",
            lambda r: (
                r["scope"] == "K20"
                and r["mode"] == "quota"
                and r["ranker"] in ("max_p", "lr_signed")
                and r["reference"] in ("lac/K_gap", "aps/K_gap")
            ),
            "dataset model ranker reference n cp_accepted accepted wrong accepted_misses",
        ),
        (
            "method/changes",
            "cost",
            lambda r: True,
            "model dataset rule source n changed harmful added removed "
            "added_errors removed_errors upper_left upper_right passes",
        ),
        (
            "full_catalog/metrics",
            "full_catalog",
            lambda r: r["scheme"] == "pooled" and r["model"]=="laya-421m",
            "dataset model arm generator K method cal_assigned "
            "n retrieved covered accepted wrong_singleton mean_size",
        ),
    ]
    for file, name, keep, fields in selections:
        selected = [
            {key: r[key] for key in fields.split()} for r in read(source / f"{file}.csv") if keep(r)
        ]
        write(output / f"{name}.csv", selected)


def summarize(tables):
    """Calculate differences from unrounded numerators on the two paired panels."""
    raw = read(tables / "massive.csv")
    counts = {(r["model"], r["rule"], r["group"]): r for r in raw}
    if len(raw) != len(counts) or len(raw) != 4 * len(MODELS):
        raise ValueError("Expected a complete six-system panel")
    decisions = {
        r["model"]: r
        for r in read(tables / "decisions.csv")
        if r["dataset"] == "massive" and r["score"] == "lac"
    }
    for m, label in MODELS.items():
        stats = []
        check = decisions[m]
        for rule, when in (("pool", "before"), ("K_gap", "after")):
            high, low = (counts[m, rule, g] for g in ("high", "low"))
            for r in (high, low):
                if not (
                    0 <= int(r["covered"]) <= int(r["hits"]) <= int(r["lists"])
                    and 0
                    <= int(r["accepted_misses"])
                    <= int(r["wrong"])
                    <= int(r["accepted"])
                    <= int(r["lists"])
                ):
                    raise ValueError(f"Invalid counts for {m}")
            gap = 100 * (
                int(high["covered"]) / int(high["hits"]) - int(low["covered"]) / int(low["hits"])
            )
            accepted = int(high["accepted"]) + int(low["accepted"])
            wrong = int(high["wrong"]) + int(low["wrong"])
            if (
                int(high["lists"]) + int(low["lists"]) != 5858
                or accepted + int(check["deferred_" + when]) != 5858
                or wrong != int(check["wrong_" + when])
            ):
                raise ValueError(f"Routing and coverage tables disagree for {m}")
            stats.append((gap, accepted, wrong))
        pooled, grouped = stats
        yield label, pooled[0], grouped[0], grouped[1] - pooled[1], grouped[2] - pooled[2]


def report(tables):
    print("MASSIVE en-US · K = 20 · 5,858 lists · LAC")
    print("| Model | Pooled gap (pp) | Grouped gap (pp) | Δ automatic | Δ wrong |")
    print("|---|---:|---:|---:|---:|")
    for label, before, after, accepted, wrong in summarize(tables):
        print(f"| {label} | {before:.2f} | {after:.2f} | {accepted:+d} | {wrong:+d} |")
    print("Gap = high minus low coverage on hits. Changes = grouped minus pooled on all lists.")
    rows = read(tables / "cost.csv")
    passed = sum(float(r["upper_left"]) <= 0 and float(r["upper_right"]) <= 0 for r in rows)
    print(f"Cost audit across both endpoints: {passed}/{len(rows)} comparisons passed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--from-run", type=Path, help="Directory with completed analyses")
    args = cli.parse_args()
    target = ROOT / "tables"
    if args.from_run:
        target = ROOT / "output/tables"
        export(args.from_run, target)
    report(target)
