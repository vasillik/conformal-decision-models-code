import numpy as np
import pytest

from cdm.conformal import toy
from cdm.conformal.calibrate import (
    conformal_quantile,
    min_group_size,
    mondrian_thresholds,
    prediction_sets,
    thresholds_for,
)
from cdm.conformal.procedures import run_procedure
from cdm.conformal.scores import Probs, aps_scores, gold_scores, label_scores, lac_scores
from cdm.conformal.splits import assert_disjoint, budget_rows, membership, split_base_ids

# ----------------------------------------------------------------------------- scores


def test_probs_from_logits_masks_and_normalises():
    pr = Probs.from_logits([np.array([0.0, 0.0]), np.array([1.0, 2.0, 3.0])])
    assert pr.mask.tolist() == [[True, True, False], [True, True, True]]
    np.testing.assert_allclose(pr.p.sum(axis=1), 1.0)
    assert pr.p[0, 2] == 0.0
    np.testing.assert_allclose(pr.p[0, :2], [0.5, 0.5])


def test_probs_per_item_temperature():
    z = [np.array([0.0, 1.0]), np.array([0.0, 1.0])]
    pr = Probs.from_logits(z, temperature=np.array([1.0, 2.0]))
    assert pr.p[0, 1] > pr.p[1, 1] > 0.5


def test_lac_scores_and_sets():
    pr = Probs.from_vectors([np.array([0.7, 0.2, 0.1]), np.array([0.5, 0.5])])
    s = lac_scores(pr)
    np.testing.assert_allclose(s[0], [0.3, 0.8, 0.9])
    assert np.isinf(s[1, 2])
    sets = prediction_sets(s, pr.mask, 0.8)
    assert sets.tolist() == [[True, True, False], [True, True, False]]


def test_aps_scores_by_hand():
    pr = Probs.from_vectors([np.array([0.2, 0.5, 0.3])])
    s = aps_scores(pr, u=np.array([0.5]))
    # ranking: opt1 (0.5), opt2 (0.3), opt0 (0.2)
    np.testing.assert_allclose(s[0], [0.8 + 0.1, 0.25, 0.5 + 0.15])


def test_aps_with_u_one_is_cumulative_mass():
    pr = Probs.from_vectors([np.array([0.2, 0.5, 0.3])])
    s = aps_scores(pr, u=np.array([1.0]))
    np.testing.assert_allclose(s[0], [1.0, 0.5, 0.8])


def test_aps_sets_are_ranking_prefixes():
    rng = np.random.default_rng(0)
    pr = Probs.from_logits([rng.normal(size=rng.integers(2, 21)) for _ in range(500)])
    s = label_scores("aps", pr, rng)
    for q in (0.3, 0.6, 0.9):
        sets = prediction_sets(s, pr.mask, q)
        for i in range(pr.n):
            order = np.argsort(-pr.p[i, : pr.k[i]], kind="stable")
            member = sets[i, order]
            # once an option is excluded, every lower-ranked option is excluded
            assert not np.any(member[1:] & ~member[:-1]), i


def test_aps_ties_are_randomised_but_scores_valid():
    pr = Probs.from_vectors([np.full(4, 0.25)] * 2000)
    rng = np.random.default_rng(1)
    s = label_scores("aps", pr, rng)
    g = gold_scores(s, np.zeros(2000, dtype=int))
    # gold among 4 tied options: score ~ Uniform(0, 1) after randomisation
    assert abs(g.mean() - 0.5) < 0.03
    assert np.all((g >= 0) & (g <= 1))


def test_aps_requires_rng():
    with pytest.raises(ValueError, match="rng"):
        label_scores("aps", Probs.from_vectors([np.array([1.0])]))


# ----------------------------------------------------------------------------- calibrate


@pytest.mark.parametrize("n,expected_rank", [(9, 9), (19, 18), (99, 90), (1000, 901)])
def test_conformal_quantile_rank(n, expected_rank):
    scores = np.arange(1, n + 1, dtype=float)
    assert conformal_quantile(scores, 0.1) == expected_rank


def test_conformal_quantile_infinite_when_too_few():
    assert min_group_size(0.1) == 9
    assert np.isinf(conformal_quantile(np.arange(8.0), 0.1))
    assert np.isfinite(conformal_quantile(np.arange(9.0), 0.1))
    assert np.isinf(conformal_quantile(np.array([]), 0.1))


def test_mondrian_small_group_gives_full_sets():
    scores = np.r_[np.linspace(0, 1, 100), [0.1, 0.2, 0.3]]
    groups = [5] * 100 + [20] * 3
    table = mondrian_thresholds(scores, groups, 0.1)
    assert np.isfinite(table[5]) and np.isinf(table[20])
    q = thresholds_for([5, 20, 10], table)
    assert np.isinf(q[1]) and np.isinf(q[2])  # unseen group -> full set too
    pr = Probs.from_vectors([np.full(5, 0.2), np.full(20, 0.05), np.full(10, 0.1)])
    sets = prediction_sets(lac_scores(pr), pr.mask, q)
    assert sets[1].sum() == 20 and sets[2].sum() == 10


# ----------------------------------------------------------------------------- guarantees


def synthetic_data(n, rng, k_values=(5, 10, 20)):
    """Miscalibrated model on purpose: true labels follow a *sharper* softmax than the
    model's, and the miscalibration differs by K, so pooled LAC misses per K."""
    k = rng.choice(np.asarray(k_values), size=n)
    logits, gold = [], np.empty(n, dtype=int)
    for i, ki in enumerate(k):
        z = rng.normal(size=ki)
        z[rng.integers(ki)] += 2.0
        logits.append(z)
        t = np.exp(1.5 * z - (1.5 * z).max())
        gold[i] = rng.choice(ki, p=t / t.sum())
    return Probs.from_logits(logits), gold, k


@pytest.mark.slow
@pytest.mark.parametrize("method", ["lac", "aps"])
def test_mondrian_per_group_coverage_over_200_splits(method):
    alpha, n_cal, n_test, reps = 0.1, 600, 600, 200
    rng = np.random.default_rng(123)
    cov = {5: [], 10: [], 20: []}
    marginal_pooled = []
    for _ in range(reps):
        cal_p, cal_y, cal_k = synthetic_data(n_cal, rng)
        te_p, te_y, te_k = synthetic_data(n_test, rng)
        res = run_procedure(
            method,
            "mondrian",
            alpha,
            cal_p,
            cal_y,
            te_p,
            rng,
            cal_groups=cal_k.tolist(),
            test_groups=te_k.tolist(),
        )
        hit = res.sets[np.arange(te_p.n), te_y]
        for kv in cov:
            cov[kv].append(hit[te_k == kv].mean())
        pooled = run_procedure(method, "pooled", alpha, cal_p, cal_y, te_p, rng)
        marginal_pooled.append(pooled.sets[np.arange(te_p.n), te_y].mean())
    for kv, vals in cov.items():
        assert np.mean(vals) >= 1 - alpha - 0.01, (kv, np.mean(vals))
        assert np.mean(vals) <= 1 - alpha + 0.03, (kv, np.mean(vals))  # not trivially full
    assert np.mean(marginal_pooled) >= 1 - alpha - 0.01


def test_varying_list_size_coverage():
    """Check coverage within 0.015 of the reference simulation."""
    res = toy.run(seeds=3)
    lac_pooled = {4: 0.951, 5: 0.932, 8: 0.857, 10: 0.807}
    for kv, target in lac_pooled.items():
        assert abs(res[("lac", "pooled")][kv][0] - target) < 0.015, kv
    for key in [("lac", "mondrian"), ("aps", "pooled"), ("aps", "mondrian")]:
        for kv in (4, 5, 8, 10):
            assert abs(res[key][kv][0] - 0.9) < 0.015, (key, kv)
        assert abs(res[key]["marginal"] - 0.9) < 0.01


# ----------------------------------------------------------------------------- splits


def test_split_base_ids_sizes_and_disjoint():
    ids = [f"b{i}" for i in range(100) for _ in range(6)]  # 6 variants per base item
    sp = split_base_ids(ids, {"fit": 10, "cal": 0.3, "test": -1}, seed=0)
    assert [len(v) for v in sp.values()] == [10, 30, 60]
    assert_disjoint(sp)
    m = membership(ids, sp)
    # every variant of a base item is in the same split
    for i in range(100):
        assert len(set(m[6 * i : 6 * i + 6])) == 1


def test_split_rejects_overrequest():
    with pytest.raises(ValueError):
        split_base_ids(range(10), {"a": 8, "b": 5}, seed=0)


def test_assert_disjoint_detects_overlap():
    with pytest.raises(AssertionError, match="both"):
        assert_disjoint({"a": np.array([1, 2]), "b": np.array([2, 3])})


def test_budget_rows_paired_design_uses_same_base_items():
    base = np.repeat(np.arange(50), 6)
    six = [(5, "r"), (10, "r"), (20, "r"), (5, "c"), (10, "c"), (20, "c")]
    groups = [g for _ in range(50) for g in six]  # row 6*i + j = base i, group j
    rows = budget_rows(base, groups, budget=10, seed=3)
    assert rows.size == 60
    chosen: dict = {}
    for r in rows:
        chosen.setdefault(groups[r], set()).add(int(base[r]))
    assert len(chosen) == 6
    first = next(iter(chosen.values()))
    assert all(c == first for c in chosen.values()) and len(first) == 10


def test_budget_rows_small_group_keeps_everything():
    base = np.r_[np.arange(30), np.arange(30, 35)]
    groups = ["big"] * 30 + ["small"] * 5
    rows = budget_rows(base, groups, budget=10, seed=0)
    assert (np.asarray(groups)[rows] == "small").sum() == 5
    assert (np.asarray(groups)[rows] == "big").sum() == 10


def test_mondrian_accepts_tuple_group_keys():
    rng = np.random.default_rng(0)
    pr = Probs.from_logits([rng.normal(size=5) for _ in range(200)])
    gold = rng.integers(5, size=200)
    groups = [(5, "r") if i % 2 else (5, "c") for i in range(200)]
    res = run_procedure(
        "lac", "mondrian", 0.1, pr, gold, pr, rng, cal_groups=groups, test_groups=groups
    )
    assert set(res.thresholds) == {(5, "r"), (5, "c")}
    assert res.n_cal == {(5, "c"): 100, (5, "r"): 100}
