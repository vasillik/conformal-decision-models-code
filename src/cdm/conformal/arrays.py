from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np


def object_array(values: Sequence[Hashable]) -> np.ndarray:
    """1-D object array that keeps tuple keys like (K, composition) intact.

    ``np.asarray(list_of_tuples, dtype=object)`` would build a 2-D array instead.
    """
    out = np.empty(len(values), dtype=object)
    out[:] = list(values)
    return out


def factorize(values: Sequence[Hashable]) -> tuple[np.ndarray, list[Hashable]]:
    """Integer codes per value plus the unique keys in first-seen order.

    Compare codes rather than ``array == key``: numpy broadcasts a tuple key elementwise.
    """
    index: dict[Hashable, int] = {}
    codes = np.fromiter((index.setdefault(v, len(index)) for v in values), dtype=np.int64)
    return codes, list(index)
