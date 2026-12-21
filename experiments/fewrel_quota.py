"""Exploratory matched-workload intervals for the frozen FewRel experiment.

The two retrieval lists for each request receive the same multiplicity. We
re-estimate the reference policy's acceptance count inside each bootstrap draw.
The fitting partition, regression and ordering are fixed.
"""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import yaml
from experiments.analyze_fewrel import GUARDS, inputs

from cdm.analysis.fewrel import (
    GENERATORS,
    MODELS,
    REPLICATES,
    SEED,
    FewRelPanel,
    load_scored,
    paired_weights,
    resampled_thresholds,
    signed_error_ranking,
)
from cdm.conformal.scores import Probs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/fewrel/v1"


def selected_errors(order, multiplicity, wrong, quota):
    """Stop at a quota, including just enough repeats of the boundary list."""
    ordered = multiplicity[order]
    remaining = quota - np.cumsum(ordered, axis=0, dtype=np.int32) + ordered
    taken = np.minimum(ordered, np.maximum(0, remaining))
    if not np.array_equal(taken.sum(axis=0), quota):
        raise ValueError("unachievable quota")
    return (taken * wrong[order, None]).sum(axis=0)


def analyze(panel, model, prior):
    probs = Probs.from_logits([r["logits"] for r in panel.rows])
    top = probs.p.argmax(axis=1)
    wrong = ~panel.truth[np.arange(len(top)), top]
    signed, coefficients = signed_error_ranking(panel, probs, wrong)
    if signed is None:
        raise ValueError("Undefined signed ranking")
    np.testing.assert_allclose(coefficients["beta"], prior["ranking"]["fit"]["beta"], atol=1e-8)
    cal = panel.cal
    found = panel.truth.any(axis=1)
    gold = np.full(len(top), np.inf)
    gold[found] = 1 - probs.p[panel.truth]
    a, b = paired_weights(panel, REPLICATES)
    test = panel.test[panel.k[panel.test] == 20]
    weights = b.repeat(2, axis=0)
    if len(test) != 5888 or not np.all(weights.sum(axis=0) == len(test)):
        raise ValueError("wrong test panel")
    for j, g in enumerate(GENERATORS):
        if not (panel.groups["generator"][test[j::2]] == g).all():
            raise ValueError("mismatched ordering")
    scores = np.sort(1 - probs.p[test], axis=1)[:, :2]
    selected = np.zeros_like(weights, dtype=bool)
    for high in (True, False):
        use = (panel.k[cal] == 20) & found[cal] & (panel.high[cal] == high)
        cutoff = resampled_thresholds(gold[cal[use]], a[use])
        mask = panel.high[test] == high
        selected[mask] = (scores[mask, 0, None] <= cutoff) & (scores[mask, 1, None] > cutoff)
    counts = weights * selected
    actual = (counts * wrong[test, None]).sum(axis=0)
    quota = counts.sum(axis=0)
    target = prior["ranking"]["lac"]
    if (quota[0], actual[0]) != (
        target["K_gap"]["both"]["accepted"],
        target["K_gap"]["both"]["wrong"],
    ):
        raise ValueError("grouped LAC mismatch")
    np.testing.assert_allclose(
        np.quantile(actual[1:] * 1000 / len(test), [0.025, 0.975]),
        prior["K20"]["lac"]["both"]["K_gap"]["wrong_per_1000"]["ci95"],
    )
    keys = np.array(
        [hashlib.sha256(f"{SEED}/{panel.rows[i]['item_id']}".encode()).hexdigest() for i in test]
    )
    whole = np.arange(len(test))
    sources = [whole[j::2] for j in range(len(GENERATORS))]
    for approach, parts in (("shared", [whole]), ("per_retriever", sources)):
        errors = {}
        for name, value in (("lr_signed", signed[test]), ("max_p", probs.p[test].max(axis=1))):
            total = np.zeros(len(quota), np.int64)
            for part in parts:
                order = part[np.lexsort((keys[part], -value[part]))]
                local = counts[part].sum(axis=0)
                for start in range(0, len(quota), 200):
                    block = slice(start, start + 200)
                    total[block] += selected_errors(
                        order, weights[:, block], wrong[test], local[block]
                    )
            if total[0] != target[approach][name]["both"]["wrong"]:
                raise ValueError(f"{name} mismatch")
            errors[name] = total
        for baseline, ref in (("grouped_lac", actual), ("max_p", errors["max_p"])):
            delta = (errors["lr_signed"] - ref) * 1000 / len(test)
            lo, hi = np.quantile(delta[1:], [0.025, 0.975])
            yield dict(
                model=model,
                quota=approach,
                reference=baseline,
                n=len(test),
                accepted=int(quota[0]),
                reference_errors=int(ref[0]),
                signed_errors=int(errors["lr_signed"][0]),
                delta_per_1000=delta[0],
                ci95_lo=lo,
                ci95_hi=hi,
                draws=REPLICATES,
            )


def main():
    rows, catalog, hashes = inputs()
    guards = json.loads(GUARDS.read_text())
    records = []
    for model in MODELS:
        config = yaml.safe_load((ROOT / f"configs/models/{model}.yaml").read_text())
        folder = ROOT / "results/logits" / model / "fewrel_v1"
        scored = load_scored(rows, folder, config, hashes["input_sha256"], guards)
        panel = FewRelPanel.create(scored, catalog)
        prior = json.loads((OUT / f"{model}.json").read_text())
        records.extend(analyze(panel, model, prior))
        print(model, flush=True)
    stream = io.StringIO()
    table = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
    table.writeheader()
    table.writerows(records)
    name = OUT / "quota.csv"
    if name.exists() and name.read_text() != stream.getvalue():
        raise ValueError("Different quota file already exists")
    name.write_text(stream.getvalue())


if __name__ == "__main__":
    main()
