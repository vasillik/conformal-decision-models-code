"""Evaluate the Laya permutations, masked text and list-only controls in Appendix E."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from build_controls import list_only
from control_inputs import (
    ASSIGNMENT,
    CORPORA,
    ROOT,
    SEED,
    Prediction,
    check_assignment,
    frozen_calibration,
    require,
    scored_panel,
    sha,
    validate_probe,
)

REPS = 2000
METHODS = ("lac", "aps")
MENUS = ("nearest", "wider", "menu")


def paired(a, b):
    """Changes relative to a, comparing actual label IDs rather than displayed positions."""
    shared = a.probs.keys() | b.probs.keys()
    distance = [abs(a.probs.get(x, 0) - b.probs.get(x, 0)) for x in sorted(shared)]
    out = dict(
        top1_changed=a.top != b.top,
        first_max_changed=a.first_max != b.first_max,
        tie_either=a.tie or b.tie,
        probability_tv=sum(distance) / 2,
        max_abs_p=max(distance),
    )
    if a.token and b.token:
        out["tokens_identical"] = a.token == b.token
    for m in METHODS:
        x, y = a.sets[m], b.sets[m]
        single_x, single_y = len(x) == 1, len(y) == 1
        out.update(
            {
                f"{m}/set_changed": x != y,
                f"{m}/jaccard": len(x & y) / len(x | y) if x | y else 1.0,
                f"{m}/singleton_changed": single_x != single_y,
                f"{m}/singleton_label_changed": (x != y if single_x and single_y else None),
                f"{m}/automation_delta": int(single_y) - int(single_x),
                f"{m}/empty_to_single": not x and single_y,
                f"{m}/multi_to_single": len(x) > 1 and single_y,
                f"{m}/single_to_empty": single_x and not y,
                f"{m}/single_to_multi": single_x and len(y) > 1,
            }
        )
    return out


def levels(pred, probe, gold):
    """For the masked arm the original probe remains diagnostic. There is no target."""
    out = dict(probe_top1=pred.top == probe, probe_probability=pred.probs[probe])
    if gold is not None:
        out.update(
            target_available=gold in pred.probs,
            target_top1=pred.top == gold,
            target_top1_available=pred.top == gold if gold in pred.probs else None,
        )
    for m, labels in pred.sets.items():
        one = len(labels) == 1
        out.update(
            {
                f"{m}/probe_in_set": probe in labels,
                f"{m}/size": len(labels),
                f"{m}/empty": not labels,
                f"{m}/full": len(labels) == len(pred.probs),
                f"{m}/singleton": one,
            }
        )
        if gold is not None:
            out.update(
                {
                    f"{m}/target_in_set": gold in labels,
                    f"{m}/target_in_set_available": gold in labels if gold in pred.probs else None,
                    f"{m}/wrong_single": one and gold not in labels,
                    f"{m}/selective_risk": gold not in labels if one else None,
                }
            )
    return out


def summarize(obs, stream):
    """Point estimates and paired cluster percentiles. Each element is (cluster_id, metrics).

    Order cells have exactly three rows per cluster. This equals averaging
    permutations per request for unconditional metrics. For conditional metrics
    use the true at-risk denominator. Content clusters keep all repeated donors.
    """
    refs, metrics = zip(*obs, strict=True)
    names = list(metrics[0])
    require(all(row.keys() == metrics[0].keys() for row in metrics), "mixed outcomes")
    clusters, inverse = np.unique(refs, return_inverse=True)
    n = len(clusters)
    matrix = np.asarray([[row[k] for k in names] for row in metrics], dtype=float)
    defined = np.asarray([[row[k] is not None for k in names] for row in metrics])
    require(np.isfinite(matrix[defined]).all(), "invalid statistic")
    totals = np.zeros((n, len(names) * 2))
    np.add.at(totals, inverse, np.column_stack([np.nan_to_num(matrix), defined]))
    rng = np.random.default_rng(int(sha(f"{SEED}/bootstrap/{stream}".encode()), 16))
    weights = rng.multinomial(n, np.full(n, 1 / n), size=REPS)
    top, bottom = np.split(totals.sum(axis=0), 2)
    num, den = np.split(weights @ totals, 2, axis=1)
    summary = {}
    for j, key in enumerate(names):
        valid = den[:, j] > 0
        values = num[valid, j] / den[valid, j]
        summary[key] = dict(
            numerator=float(top[j]),
            denominator=int(bottom[j]),
            estimate=float(top[j] / bottom[j]) if bottom[j] else None,
            defined=len(values),
            undefined_reason=None if bottom[j] else "zero_denominator",
            ci95=np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None,
        )
    return dict(pairs=len(obs), clusters=n, stats=summary)


def order_effect(rows, predicted, ds, model):
    groups = defaultdict(list)
    by_ref = defaultdict(set)
    for row in rows:
        if not row["intervention"].startswith("perm"):
            continue
        uid, ref = row["item_id"], row["archive_id"]
        old, new = predicted[ref], predicted[uid]
        by_ref[ref].add(tuple(row["options"]))
        change = paired(old, new)
        require(
            change["tokens_identical"] == (model == "clef"), f"{uid}: token invariance mismatch"
        )
        target = row["gold"]
        change["accuracy_delta"] = int(new.top == target) - int(old.top == target)
        for m in METHODS:
            a, b = old.sets[m], new.sets[m]
            change[f"{m}/coverage_delta"] = int(target in b) - int(target in a)
            change[f"{m}/wrong_single_delta"] = int(len(b) == 1 and target not in b) - int(
                len(a) == 1 and target not in a
            )
        for name in ("all", f"K{row['K']}/{row['composition']}"):
            groups[name].append((row["base_id"], change))
    require(
        len(by_ref) == 600 and all(len(variants) == 3 for variants in by_ref.values()), "order set"
    )
    result = {}
    for cell, obs in groups.items():
        counts = Counter(b for b, _ in obs)
        require(
            len(counts) == 100 and set(counts.values()) == {18 if cell == "all" else 3},
            "order panel",
        )
        cell_report = summarize(obs, f"{ds}/order")
        stats = cell_report["stats"]
        for m in METHODS:
            added = sum(stats[f"{m}/{kind}_to_single"]["numerator"] for kind in ("empty", "multi"))
            removed = sum(
                stats[f"{m}/single_to_{kind}"]["numerator"] for kind in ("empty", "multi")
            )
            require(
                added + removed == stats[f"{m}/singleton_changed"]["numerator"], "transition counts"
            )
            require(
                added - removed == stats[f"{m}/automation_delta"]["numerator"], "transition sign"
            )
        result[cell] = cell_report
    return result


def numeric_delta(a, b, fields):
    # No subtraction of conditional ratios that may be defined on different rows.
    return {k: float(b[k]) - float(a[k]) for k in fields}


def content_effect(rows, predicted, ds):
    groups = defaultdict(list)
    donors = set()
    missing = 0
    count = 0
    fields = [
        "probe_top1",
        "probe_probability",
        *[f"{m}/probe_in_set" for m in METHODS],
        *[f"{m}/singleton" for m in METHODS],
    ]
    for r in rows:
        if r["intervention"] != "nearest-swap":
            continue
        count += 1
        ref, probe, donor = r["archive_id"], r["probe_intent"], r["gold"]
        cluster = r["donor_base_id"]
        donors.add(cluster)
        stats = {}
        for menu in MENUS:
            prefix = ref + "|" + menu
            ids = {
                "original": ref if menu == "nearest" else prefix,
                "mask": prefix + "-mask",
                "swap": prefix + "-swap",
            }
            baseline = predicted[ids["original"]]
            for arm, uid in ids.items():
                sample = predicted[uid]
                require(sample.probs.keys() == baseline.probs.keys(), f"{uid}: unmatched labels")
                target = {"original": probe, "mask": None, "swap": donor}[arm]
                metrics = levels(sample, probe, target)
                stats[menu, arm] = metrics
                if arm != "original":
                    metrics.update(paired(baseline, sample))
                    metrics.update(
                        {
                            "delta/" + k: v
                            for k, v in numeric_delta(
                                stats[menu, "original"], metrics, fields
                            ).items()
                        }
                    )
                if arm == "swap":
                    available = donor in sample.probs
                    missing += int(not available)
                    metrics.update(
                        {
                            "donor_top1_transition": baseline.top != donor and sample.top == donor,
                            "switch_to_donor_if_available": (
                                baseline.top != donor and sample.top == donor if available else None
                            ),
                            "switch_to_donor_if_at_risk": (
                                sample.top == donor if available and baseline.top != donor else None
                            ),
                            "donor_probability_delta": (
                                sample.probs[donor] - baseline.probs[donor] if available else None
                            ),
                        }
                    )
                groups[f"{menu}/{arm}"].append((cluster, metrics))
        for arm in ("original", "mask", "swap"):
            for alternative in ("wider", "menu"):
                key = f"{alternative}_minus_nearest/{arm}"
                groups[key].append(
                    (cluster, numeric_delta(stats["nearest", arm], stats[alternative, arm], fields))
                )
    require(
        (count, len(donors), missing) == ((100, 75, 1) if ds == "clinc150" else (100, 82, 0)),
        "donor support",
    )
    result = {k: summarize(v, f"{ds}/donor") for k, v in groups.items()}
    for menu in MENUS:
        for arm in ("original", "swap"):
            stats = result[f"{menu}/{arm}"]["stats"]
            found = stats["target_available"]["numerator"]
            for method in METHODS:
                observed = stats[f"{method}/target_in_set"]
                conditional = stats[f"{method}/target_in_set_available"]
                require(
                    observed["numerator"] == conditional["numerator"]
                    and found == conditional["denominator"],
                    "missing target was dropped",
                )
                accepted = stats[f"{method}/singleton"]["numerator"]
                risk = stats[f"{method}/selective_risk"]
                require(
                    risk["denominator"] == accepted
                    and risk["numerator"] == stats[f"{method}/wrong_single"]["numerator"],
                    "selective risk mismatch",
                )
    return result


def evaluate(ds, model, rows, records, run):
    calibration, archive = frozen_calibration(ds, model)
    check_assignment(ds, calibration)
    for field in ("prompt", "precision", "revision"):
        require(
            run["hf_revision" if field == "revision" else field] == calibration[field],
            f"{model}: changed {field}",
        )
    q = calibration["thresholds"]
    predicted = {}
    controls = []
    by_id = {r["item_id"]: r for r in rows}
    for r in rows:
        uid = r["item_id"]
        ref = validate_probe(r, archive)
        pred = Prediction.from_record(r, records[uid], q)
        predicted[uid] = pred
        if r["intervention"] == "original":
            saved = Prediction.from_record(ref, dict(ref, option_ids=ref["options"]), q)
            controls.append((r["base_id"], paired(saved, pred)))
        if r["intervention"].endswith(("-mask", "-swap")):
            kind = r["intervention"].split("-")[0]
            key = r["archive_id"] + "|" + kind
            base = r["archive_id"] if kind == "nearest" else key
            require(r["options"] == by_id[base]["options"], f"{uid}: labels reordered")
            if r["intervention"].endswith("-swap"):
                common = by_id[r["archive_id"] + "|nearest-swap"]
                require(r["donor_base_id"] == common["donor_base_id"], f"{uid}: donor mismatch")
    control = summarize(controls, f"{ds}/replay")
    control["largest_abs_probability_change"] = max(v["max_abs_p"] for _, v in controls)
    return dict(
        calibration=calibration,
        original_rescore=control,
        order=order_effect(rows, predicted, ds, model),
        content=content_effect(rows, predicted, ds),
    )


def main():
    model = "laya-421m"
    panel, records, run, audit = scored_panel(ROOT / "results/logits", model)
    results = dict(
        model=model,
        inputs=audit,
        bootstrap_reps=REPS,
        seed=SEED,
        alpha=0.1,
        temperature=1.0,
        cal_assignment=ASSIGNMENT,
        corpora={},
        list_only=list_only(),
    )
    for ds in CORPORA:
        rows = [r for r in panel if r["dataset"] == ds]
        results["corpora"][ds] = evaluate(ds, model, rows, records, run)
    path = ROOT / "results/replication/laya-controls.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(results, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
