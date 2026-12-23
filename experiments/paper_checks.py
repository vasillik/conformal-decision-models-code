"""Recompute the aggregate checks for the arXiv revision. Private inputs stay local.

Run from the root with .venv/bin/python experiments/paper_checks.py.
Only optional aggregate output is written. No inference and no network calls.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

import selective_baselines as rank
from cdm.conformal.scores import Probs, label_scores
from cdm.models.request import read_rows
from run_decision_audit import MODELS, path_for, split

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PREP = RES / "logits/_prep"
PRIMARY = ("clef", "qwen3.8-27b")
GENERATORS = ("tfidf", "bge")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def table(name):
    with (RES / name).open() as f:
        return list(csv.DictReader(f))


def assignments():
    manifest = read(RES / "massive/clef.json")
    file = PREP / "holdout-v1/roles.jsonl"
    require(sha(file) == manifest["roles_sha256"], "roles digest")
    roles = {r["base_id"]: r for r in read_rows(file)}
    source = list(read_rows(ROOT / "artifacts/lists/massive_v1.jsonl.gz"))
    cells = [(k, g) for k in (5, 10, 20) for g in GENERATORS]
    totals = Counter()
    for r in source:
        if r["split"] not in ("cal", "risk"):
            continue
        b = r["base_id"]
        key = f"20261222/cell/{b}".encode()
        cell = cells[int(hashlib.sha256(key).hexdigest(), 16) % 6]
        require(
            cell == (r["K"], r["composition"]) and roles[b]["cell"] == f"{cell[0]}/{cell[1]}",
            "cell",
        )
        gap = r["retrieval_scores"][0] - r["retrieval_scores"][1]
        high = gap > manifest["design"]["gap_medians"][cell[1]]
        counts = (r["split"], *cell, "high" if high else "low")
        totals[counts, "assigned"] += 1
        totals[counts, "hits"] += int(r["gold"] in r["options"])
    return {
        "/".join(map(str, label)): dict(assigned=v, hits=totals[label, "hits"])
        for (label, k), v in sorted(totals.items())
        if k == "assigned"
    }


def costs():
    records = table("method/changes.csv")
    require(len(records) == 108, "audit family")
    good = []
    both = Counter()
    ns = {}
    sizes = []
    rejection = Counter()
    for row in records:
        a, r, h, m = [int(row[k]) for k in ("added", "removed", "harmful", "changed")]
        require(
            a + r == m and h == int(row["added_errors"]) + r - int(row["removed_errors"]),
            "switch counts",
        )
        key = (row["dataset"], row["model"], row["rule"])
        ns.setdefault((row["dataset"], row["source"]), int(row["n"]))
        require(ns[row["dataset"], row["source"]] == int(row["n"]), "audit n")
        sizes.append(m)
        left, right = [float(row[k]) for k in ("upper_left", "upper_right")]
        require((row["passes"] == "True") == (max(left, right) <= 0), "endpoint comparison")
        # Work in tenths of a unit to keep ties exact.
        errors = int(row["added_errors"]) - int(row["removed_errors"])
        if max(10 * errors - (a - r), 10 * errors - 5 * (a - r)) <= 0:
            good.append(row)
            both[key] += 1
            rejection[left > 0, right > 0] += 1

    return dict(
        n={"/".join(k): v for k, v in ns.items()},
        min=int(min(sizes)),
        max=int(max(sizes)),
        median=float(np.median(sizes)),
        no_changes=sizes.count(0),
        lt13=sum(n < 13 for n in sizes),
        favorable=good,
        favorable_both=sum(n == 2 for n in both.values()),
        blocked={str(k): v for k, v in rejection.items()},
    )


def analyze(model):
    panel, report = next(rank.load_panel(model, "massive_v1"))
    p = Probs.from_logits([r["logits"] for r in panel.rows])
    winner = p.p.argmax(axis=1)
    wrong = ~panel.truth[np.arange(len(winner)), winner]
    present = panel.truth.any(axis=1)
    generator = panel.groups["generator"]
    test = panel.test[panel.k[panel.test] == 20]
    fit = panel.fit[panel.k[panel.fit] == 20]
    allorders, _ = rank.rank_scores(panel, p, wrong)
    ids = np.array([rank.id_key(r["item_id"]) for r in panel.rows])
    score = allorders["lr_signed"]
    order = rank.Ranking.create(score, ids, fit, test).order
    policies = rank.policies(panel, p)
    aps = label_scores("aps", p, np.random.default_rng([20261222, 1]))
    ap = policies["aps/K_gap"]
    singleton = ap.accepted(test, ap.cutoffs(panel.cal))
    tie = (p.p[test] == p.p[test].max(axis=1)[:, None]).sum(axis=1) > 1
    different = aps[test].argmin(axis=1) != winner[test]
    require(not (different & ~tie & singleton).any(), "unexpected ranking change")
    results = {
        "aps_tied_single": int((tie & singleton).sum()),
        "aps_alternative": int((different & singleton).sum()),
    }
    take = policies["lac/K_gap"]
    cp = take.accepted(test, take.cutoffs(panel.cal))
    signed = np.zeros(len(test), bool)
    signed[order[: cp.sum()]] = True
    by_source = {}
    for policy, accepted in [("lac", cp), ("signed", signed)]:
        for g in GENERATORS:
            idx = test[accepted & (generator[test] == g)]
            by_source[policy + "/" + g] = [
                len(idx),
                int((wrong[idx] & present[idx]).sum()),
                int((~present[idx]).sum()),
            ]
    match = next(
        r
        for r in table("baselines/matched.csv")
        if r["dataset"] == "massive"
        and r["model"] == model
        and r["scope"] == "K20"
        and r["reference"] == "lac/K_gap"
        and r["mode"] == "quota"
        and r["ranker"] == "lr_signed"
    )
    require(
        int(match["accepted"]) == int(cp.sum())
        and int(match["wrong"]) == int(wrong[test][signed].sum()),
        "pooled quota",
    )
    results["decisions"] = by_source
    results["worker_counts"] = {
        key: len(set(panel.workers[idx]))
        for key, idx in [
            ("fit", panel.fit),
            ("cal", panel.cal),
            ("test", panel.test),
            ("risk", split(panel)[1]),
        ]
    }
    results["worker_overlap"] = {
        label: len(set(panel.workers[u]) & set(panel.workers[v]))
        for label, u, v in [("fit_cal", panel.fit, panel.cal), ("fit_test", panel.fit, panel.test)]
    }
    if model not in PRIMARY:
        return results
    run = read(path_for(model, "massive_v1") / "run.json")
    results["runtime"] = {
        k: run[k]
        for k in ("token_budget", "chunk_size", "hf_revision", "backend_version", "source_sha256")
    }
    masks = {key: panel.groups["K_gap"] == f"20/{key}" for key in ("high", "low")}
    for rule in ("lac/pool", "lac/K", "lac/K_gap", "aps/pool"):
        stats = report["raw"][rule]
        scores = 1 - p.p if rule.startswith("lac") else aps
        group = rule.split("/")[1]
        calibrated, cut = panel.calibrate(scores, group)
        require(calibrated == stats["thresholds"], "threshold drift")
        sets = (scores[panel.test] <= cut[:, None]) & p.mask[panel.test]
        count = {}
        for name, mask in {"all": np.ones(len(winner), bool), **masks}.items():
            use = mask[panel.test]
            idx = panel.test[use]
            size = sets[use].sum(axis=1)
            covered = (sets[use] & panel.truth[idx]).any(axis=1)
            select = size == 1
            cell = "all" if name == "all" else "K20/" + name
            numbers = dict(
                n=len(idx),
                retrieved=int(present[idx].sum()),
                covered=int(covered.sum()),
                accepted=int(select.sum()),
                wrong_singleton=int((select & ~covered).sum()),
                accepted_without_gold=int((select & ~present[idx]).sum()),
            )
            require(all(stats["metrics"][cell][k] == v for k, v in numbers.items()), "cell counts")
            numbers.update(
                hit_pct=100 * numbers["covered"] / numbers["retrieved"],
                end_pct=100 * numbers["covered"] / len(idx),
                contributors_on_hits=len(set(panel.workers[idx][present[idx]])),
            )
            if name != "all":
                if rule != "aps/pool":
                    numbers.update(
                        top1=int((~wrong[idx]).sum()),
                        empty_correct=int((~wrong[idx] & (size == 0)).sum()),
                        rescued=int((wrong[idx] & covered).sum()),
                    )
                    require(
                        numbers["top1"] - numbers["empty_correct"] + numbers["rescued"]
                        == numbers["covered"],
                        "decomposition",
                    )
                for g in GENERATORS:
                    rows = generator[idx] == g
                    numbers[g] = [
                        int((rows & covered).sum()),
                        int((present[idx] & rows).sum()),
                        int(rows.sum()),
                    ]
            count[name] = numbers
        count["end_gap"] = count["high"]["end_pct"] - count["low"]["end_pct"]
        count["hit_gap"] = count["high"]["hit_pct"] - count["low"]["hit_pct"]
        count["thresholds"] = calibrated
        results[rule] = count
    results["paired"] = report["K20"]["worker"]["K_gap_minus_pool"]
    results["primary"] = report["primary"]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    checks = dict(assignments=assignments(), cost=costs(), models={})
    for model in MODELS:
        checks["models"][model] = analyze(model)
        print(model, "checked", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
