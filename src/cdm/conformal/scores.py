"""Nonconformity scores for variable-size option lists.

Items have different option counts K, so probabilities are stored padded to
``(n, K_max)`` with a boolean ``mask`` of real options. Every score function returns a
score for **every** option of every item (``inf`` at padding). Then:

- calibration score of item i = ``scores[i, gold_i]``;
- prediction set of item i     = ``{j : mask[i, j] and scores[i, j] <= q_i}``.

LAC (Sadinle et al., 1609.00451): ``s = 1 - p_y``. Deterministic.

Randomised APS (Romano et al., 2006.02544): with options sorted by descending
probability, ``s(y) = (mass ranked strictly before y) + U * p_y`` with a single
``U ~ Uniform(0, 1)`` per item. The same formula gives the calibration score
(``U * p_y`` on the true label) and the test set (``U * p`` on the boundary option); since
scores increase along the ranking, every set is a prefix of the ranking. Exact ties in
probability are ordered at random per item.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Probs:
    """Padded probability vectors over offered options."""

    p: np.ndarray  # (n, K_max) float64; 0 at padding
    mask: np.ndarray  # (n, K_max) bool

    def __post_init__(self):
        if self.p.shape != self.mask.shape or self.p.ndim != 2:
            raise ValueError("p and mask must be 2-D arrays of the same shape")

    @property
    def n(self) -> int:
        return self.p.shape[0]

    @property
    def k(self) -> np.ndarray:
        return self.mask.sum(axis=1)

    def __getitem__(self, idx) -> Probs:
        return Probs(self.p[idx], self.mask[idx])

    @classmethod
    def from_vectors(cls, vectors: Sequence[np.ndarray]) -> Probs:
        k_max = max(len(v) for v in vectors)
        p = np.zeros((len(vectors), k_max))
        mask = np.zeros((len(vectors), k_max), dtype=bool)
        for i, v in enumerate(vectors):
            p[i, : len(v)] = v
            mask[i, : len(v)] = True
        return cls(p, mask)

    @classmethod
    def from_logits(cls, logits: Sequence[np.ndarray], temperature: float | np.ndarray = 1.0):
        """Softmax over offered options (in float64). ``temperature`` may be per item."""
        k_max = max(len(v) for v in logits)
        z = np.full((len(logits), k_max), -np.inf)
        mask = np.zeros((len(logits), k_max), dtype=bool)
        for i, v in enumerate(logits):
            z[i, : len(v)] = np.asarray(v, dtype=np.float64)
            mask[i, : len(v)] = True
        t = np.asarray(temperature, dtype=np.float64)
        t = t[:, None] if t.ndim == 1 else t
        z = z / t
        z = z - z.max(axis=1, keepdims=True)
        e = np.where(mask, np.exp(z), 0.0)
        return cls(e / e.sum(axis=1, keepdims=True), mask)


def lac_scores(probs: Probs) -> np.ndarray:
    return np.where(probs.mask, 1.0 - probs.p, np.inf)


def aps_scores(probs: Probs, u: np.ndarray, tie_keys: np.ndarray | None = None) -> np.ndarray:
    """Randomised APS scores for all options. ``u``: (n,) uniforms; ``tie_keys``: (n, K_max)
    random keys that order exactly tied probabilities (drawn if None, from ``u``'s caller)."""
    n, k_max = probs.p.shape
    if tie_keys is None:
        tie_keys = np.zeros((n, k_max))
    # sort by descending prob (padding last), ties by random key
    sort_p = np.where(probs.mask, probs.p, -1.0)
    order = np.lexsort((tie_keys, -sort_p), axis=1)
    p_sorted = np.take_along_axis(probs.p, order, axis=1)
    before = np.cumsum(p_sorted, axis=1) - p_sorted
    s_sorted = before + u[:, None] * p_sorted
    scores = np.empty_like(s_sorted)
    np.put_along_axis(scores, order, s_sorted, axis=1)
    return np.where(probs.mask, scores, np.inf)


def label_scores(method: str, probs: Probs, rng: np.random.Generator | None = None) -> np.ndarray:
    """Scores for all options under ``method`` in {"lac", "aps"}; APS needs ``rng``."""
    if method == "lac":
        return lac_scores(probs)
    if method == "aps":
        if rng is None:
            raise ValueError("APS is randomised: pass rng")
        u = rng.uniform(size=probs.n)
        ties = rng.uniform(size=probs.p.shape)
        return aps_scores(probs, u, ties)
    raise ValueError(f"unknown score method {method!r}")


def gold_scores(scores: np.ndarray, gold: np.ndarray) -> np.ndarray:
    indices = np.asarray(gold)
    if (
        indices.shape != (len(scores),)
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or np.any(indices >= scores.shape[1])
    ):
        raise ValueError("expected one valid gold index per row; filter retrieval misses first")
    return scores[np.arange(len(indices)), indices]
