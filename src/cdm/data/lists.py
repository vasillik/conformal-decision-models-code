"""Nested candidate lists with random or confusable distractors.

For each base item (an utterance with a gold label):
- an ordered distractor sequence is fixed per composition, and the list at size K keeps
  the gold label plus the first K - 1 distractors, so lists are **nested** (5 within 10
  within 20);
  - ``random``: a fresh random permutation of all other labels, per base item;
  - ``confusable``: the other labels by descending label-embedding similarity to the gold
    label (the same sequence for every item of that gold label);
- the gold position is **balanced**: for each K, positions follow a shuffled
  0, 1, ..., K - 1, 0, 1, ... sequence over base items, and the random and confusable
  lists of a base item share their gold position at each K, so the composition contrast
  is not confounded with position;
- distractors fill the remaining positions in random order, drawn separately per variant.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

COMPOSITIONS = ("random", "confusable")


@dataclass(frozen=True)
class LabelSpace:
    ids: tuple[str, ...]  # label ids, e.g. CLINC intent names
    labels: tuple[str, ...]  # text shown to models
    domains: tuple[str, ...] | None = None

    def __post_init__(self):
        if len(self.ids) != len(self.labels) or len(set(self.ids)) != len(self.ids):
            raise ValueError("ids must be unique and match labels one to one")
        if self.domains is not None and len(self.domains) != len(self.ids):
            raise ValueError("domains must match ids")

    def __len__(self) -> int:
        return len(self.ids)

    def position(self) -> dict[str, int]:
        return {x: i for i, x in enumerate(self.ids)}


def render_label(label_id: str, overrides: dict[str, str] | None = None) -> str:
    """Label text shown to every model: an override, else underscores become spaces."""
    if overrides and label_id in overrides:
        return overrides[label_id]
    return label_id.replace("_", " ")


def cosine_similarity(embeddings: np.ndarray) -> np.ndarray:
    e = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return e @ e.T


def neighbour_order(sim: np.ndarray) -> np.ndarray:
    """(L, L - 1): for each label, all other labels by descending similarity
    (ties broken by label index, so the order is deterministic)."""
    n = sim.shape[0]
    out = np.empty((n, n - 1), dtype=np.int64)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        order = np.lexsort((others, -sim[i, others]))
        out[i] = others[order]
    return out


def balanced_positions(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    pos = np.resize(np.arange(k), n)
    return rng.permutation(pos)


def build_variants(
    base_ids: Sequence[str],
    texts: Sequence[str],
    gold: Sequence[int],
    space: LabelSpace,
    sim: np.ndarray,
    ks: Sequence[int],
    seed: int,
    compositions: Sequence[str] = COMPOSITIONS,
) -> list[dict]:
    """One row per (base item, K, composition). ``gold`` holds label indices into ``space``."""
    n, n_labels = len(base_ids), len(space)
    k_max = max(ks)
    if k_max > n_labels:
        raise ValueError(f"K = {k_max} exceeds the {n_labels} available labels")
    if sim.shape != (n_labels, n_labels):
        raise ValueError("similarity matrix does not match the label space")
    unknown = set(compositions) - set(COMPOSITIONS)
    if unknown:
        raise ValueError(f"unknown compositions {unknown}")
    rng = np.random.default_rng(seed)
    neighbours = neighbour_order(sim)
    gold_pos = {k: balanced_positions(n, k, rng) for k in ks}
    rows: list[dict] = []
    for i in range(n):
        g = int(gold[i])
        seq = {}
        if "random" in compositions:
            seq["random"] = rng.permutation(np.delete(np.arange(n_labels), g))[: k_max - 1]
        if "confusable" in compositions:
            seq["confusable"] = neighbours[g, : k_max - 1]
        for k in sorted(ks):
            for comp in compositions:
                distractors = rng.permutation(seq[comp][: k - 1])
                p = int(gold_pos[k][i])
                options = np.insert(distractors, p, g)
                rows.append(
                    {
                        "item_id": f"{base_ids[i]}|K{k}|{comp}",
                        "base_id": base_ids[i],
                        "text": texts[i],
                        "K": k,
                        "composition": comp,
                        "options": [space.ids[j] for j in options],
                        "gold": space.ids[g],
                        "gold_idx": p,
                    }
                )
    return rows


# ----------------------------------------------------------------------------- checks


def validate_lists(rows: Sequence[dict], space: LabelSpace, sim: np.ndarray) -> dict:
    """Acceptance checks for P3. Raises AssertionError on a hard failure; returns a report
    with the statistics (chi-square p-values, similarity and same-domain rates)."""
    pos = space.position()
    by_base: dict[tuple[str, str], dict[int, set[str]]] = {}
    gold_positions: dict[tuple[int, str], list[int]] = {}
    sims: dict[tuple[int, str], list[float]] = {}
    same_domain: dict[tuple[int, str], list[float]] = {}
    split_of_base: dict[str, str] = {}
    for r in rows:
        opts, k = r["options"], r["K"]
        assert len(opts) == k == len(set(opts)), f"bad option list in {r['item_id']}"
        assert opts[r["gold_idx"]] == r["gold"], f"gold not at gold_idx in {r['item_id']}"
        by_base.setdefault((r["base_id"], r["composition"]), {})[k] = set(opts)
        key = (k, r["composition"])
        gold_positions.setdefault(key, []).append(r["gold_idx"])
        g = pos[r["gold"]]
        others = [pos[o] for o in opts if o != r["gold"]]
        sims.setdefault(key, []).append(float(np.mean(sim[g, others])))
        if space.domains is not None:
            dom = space.domains[g]
            same_domain.setdefault(key, []).append(
                float(np.mean([space.domains[o] == dom for o in others]))
            )
        if "split" in r:
            prev = split_of_base.setdefault(r["base_id"], r["split"])
            assert prev == r["split"], f"base {r['base_id']} is in splits {prev} and {r['split']}"
    for (base, comp), lists in by_base.items():
        ks = sorted(lists)
        for a, b in zip(ks, ks[1:], strict=False):
            assert lists[a] <= lists[b], f"lists not nested for {base} {comp}: K={a} vs K={b}"
    report = {"chi2_p": {}, "mean_gold_sim": {}, "same_domain_rate": {}}
    for (k, comp), p in sorted(gold_positions.items()):
        counts = np.bincount(p, minlength=k)
        report["chi2_p"][f"K{k}/{comp}"] = float(stats.chisquare(counts).pvalue)
    for (k, comp), v in sorted(sims.items()):
        report["mean_gold_sim"][f"K{k}/{comp}"] = float(np.mean(v))
    for (k, comp), v in sorted(same_domain.items()):
        report["same_domain_rate"][f"K{k}/{comp}"] = float(np.mean(v))
    for k in sorted({k for k, _ in sims}):
        if (k, "random") in sims and (k, "confusable") in sims:
            assert np.mean(sims[(k, "confusable")]) > np.mean(sims[(k, "random")]), (
                f"confusable lists are not closer than random ones at K={k}"
            )
    return report
