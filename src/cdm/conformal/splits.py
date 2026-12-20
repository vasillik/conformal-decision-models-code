"""Splits by base item and calibration-budget subsampling.

All variants of a base item (its K = 5/10/20 lists, random/confusable) must land in the
same split; otherwise calibration and test share inputs and the comparison across K is
no longer paired.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import numpy as np

from cdm.conformal.arrays import factorize, object_array


def split_base_ids(
    base_ids: Sequence[Hashable],
    sizes: Mapping[str, int | float],
    seed: int,
) -> dict[str, np.ndarray]:
    """Assign unique base ids to named splits.

    ``sizes`` maps split name -> count (int) or fraction (float); fractions are of the
    number of unique ids. One split may be ``-1`` to take the remainder. Order of ``sizes``
    is the order of assignment.
    """
    unique = object_array(list(dict.fromkeys(base_ids)))
    n = unique.size
    rng = np.random.default_rng(seed)
    perm = unique[rng.permutation(n)]
    counts: dict[str, int] = {}
    for name, size in sizes.items():
        if size == -1:
            counts[name] = -1
        elif isinstance(size, float):
            counts[name] = int(round(size * n))
        else:
            counts[name] = int(size)
    fixed = sum(c for c in counts.values() if c >= 0)
    if list(counts.values()).count(-1) > 1:
        raise ValueError("at most one split may take the remainder")
    if fixed > n:
        raise ValueError(f"requested {fixed} base ids, only {n} available")
    out: dict[str, np.ndarray] = {}
    start = 0
    for name, c in counts.items():
        c = n - fixed if c == -1 else c
        out[name] = perm[start : start + c]
        start += c
    return out


def membership(base_ids: Sequence[Hashable], split: Mapping[str, np.ndarray]) -> np.ndarray:
    """Split name for every row (``""`` if the row's base id is in no split)."""
    lookup = {b: name for name, ids in split.items() for b in ids.tolist()}
    return object_array([lookup.get(b, "") for b in base_ids])


def assert_disjoint(split: Mapping[str, np.ndarray]) -> None:
    seen: dict[Hashable, str] = {}
    for name, ids in split.items():
        for b in ids.tolist():
            if b in seen:
                raise AssertionError(f"base id {b!r} is in both {seen[b]!r} and {name!r}")
            seen[b] = name


def budget_rows(
    base_ids: Sequence[Hashable],
    groups: Sequence[Hashable],
    budget: int,
    seed: int,
) -> np.ndarray:
    """Row indices for a calibration budget of ``budget`` base items **per group**.

    One seeded order of base ids is shared by all groups, and each group takes the first
    ``budget`` base ids (in that order) that it contains. In the paired design, where every
    base item appears in every group, all groups therefore use the same base items.
    Groups with fewer base items keep all of them.
    """
    base = object_array(base_ids)
    codes, keys = factorize(groups)
    unique = object_array(list(dict.fromkeys(base.tolist())))
    rng = np.random.default_rng(seed)
    rank = {b: r for r, b in enumerate(unique[rng.permutation(unique.size)].tolist())}
    keep = np.zeros(base.size, dtype=bool)
    for c in range(len(keys)):
        rows = np.flatnonzero(codes == c)
        ids_in_g = sorted(set(base[rows].tolist()), key=rank.__getitem__)[:budget]
        chosen = set(ids_in_g)
        keep[rows] = [b in chosen for b in base[rows].tolist()]
    return np.flatnonzero(keep)
