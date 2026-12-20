"""Text-only retrieval and separate evaluation of retrieved lists.

Neither the index nor the presentation-order function accepts an evaluation
label. A miss remains an ordinary model input with a nullable gold index.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def disjoint_train(train: Iterable[tuple[str, str]], held_out: Sequence[str]):
    excluded = {normalized(x) for x in held_out}
    return [(x, y) for x, y in train if normalized(x) not in excluded]


def unit_rows(matrix: sparse.spmatrix) -> sparse.spmatrix:
    lengths = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    return sparse.diags(1.0 / np.maximum(lengths, 1e-12)) @ matrix


def char_counts(texts: Sequence[str], vocab: dict[str, int], fit: bool):
    indices, counts, indptr = [], [], [0]
    for text in texts:
        s = " " + normalized(text) + " "
        freq = Counter(s[i : i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1))
        for gram, occurrences in freq.items():
            if fit:
                vocab.setdefault(gram, len(vocab))
            if gram in vocab:
                indices.append(vocab[gram])
                counts.append(occurrences)
        indptr.append(len(counts))
    return sparse.csr_matrix((counts, indices, indptr), shape=(len(texts), len(vocab)))


@dataclass(frozen=True)
class RankedList:
    options: list[str]
    scores: list[float]

    def present(self, base_id: str, k: int, seed: int) -> dict:
        """Share a permutation of ranks across generators for the same query and K."""
        if not 1 <= k <= len(self.options):
            raise ValueError(f"unavailable K={k}")
        key = f"{seed}|{base_id}|{k}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "big"))
        return {
            "options": [self.options[i] for i in rng.permutation(k)],
            "ranked_options": self.options[:k],
            "retrieval_scores": self.scores[:k],
        }


@dataclass(frozen=True)
class RetrievalIndex:
    labels: tuple[str, ...]
    scores: Callable[[Sequence[str]], np.ndarray]

    @classmethod
    def tfidf(cls, labels: tuple[str, ...], train: Sequence[tuple[str, str]]) -> RetrievalIndex:
        """Cosine similarity to normalized centroids of normalized train-only TF-IDF."""
        vocab = {}
        x = char_counts([s for s, _ in train], vocab, True)
        idf = 1 + np.log((1 + len(train)) / (1 + x.getnnz(axis=0)))
        positions = {label: i for i, label in enumerate(labels)}
        if set(positions) != {y for _, y in train}:
            raise ValueError("the training set must cover the label inventory")
        selector = sparse.csr_matrix(
            (np.ones(len(train)), ([positions[y] for _, y in train], range(len(train)))),
            shape=(len(labels), len(train)),
        )
        centroids = unit_rows(selector @ unit_rows(x.multiply(idf)))

        def score(texts):
            queries = unit_rows(char_counts(texts, vocab, False).multiply(idf))
            return (queries @ centroids.T).toarray()

        return cls(labels, score)

    @classmethod
    def dense(
        cls, labels: tuple[str, ...], vectors: np.ndarray, encode: Callable
    ) -> RetrievalIndex:
        """Cosine between query and displayed label embeddings from the same encoder."""

        def unit(rows):
            x = np.asarray(rows, dtype=np.float64)
            lengths = np.linalg.norm(x, axis=1, keepdims=True)
            if np.any(lengths == 0):
                raise ValueError("zero embedding")
            return x / lengths

        index = unit(vectors)
        return cls(labels, lambda texts: unit(encode(texts)) @ index.T)

    def retrieve_many(self, texts: Sequence[str], k: int) -> list[RankedList]:
        if not 1 <= k <= len(self.labels) or len(self.labels) != len(set(self.labels)):
            raise ValueError("invalid K or duplicate labels")
        scores = self.scores(texts)
        if scores.shape != (len(texts), len(self.labels)) or not np.isfinite(scores).all():
            raise ValueError("invalid score matrix")
        # Input inventory is fixed, sorted by label ID. Exact ties retain that order.
        rank = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return [
            RankedList([self.labels[j] for j in idx], row[idx].tolist())
            for row, idx in zip(scores, rank, strict=True)
        ]

    def retrieve(self, text: str, k: int) -> RankedList:
        return self.retrieve_many([text], k)[0]


def build_rows(dataset: str, base: list[dict], indices: dict[str, RetrievalIndex], ks, seed):
    """Retrieve before joining any gold data. Preserve every miss and excluded duplicate."""
    texts = [r["text"] for r in base]
    results = {name: index.retrieve_many(texts, max(ks)) for name, index in indices.items()}
    for i, r in enumerate(base):
        for k in ks:
            for name, ranking in results.items():
                listed = ranking[i].present(r["base_id"], k, seed)
                gold = f"{dataset}:{r['gold']}"
                options = listed["options"]
                hit = gold in options
                yield {
                    "item_id": f"{r['base_id']}|K{k}|{name}",
                    "base_id": r["base_id"],
                    "dataset": dataset,
                    "split": r["split"],
                    "text": r["text"],
                    "K": k,
                    "composition": name,
                    **listed,
                    "gold": gold,
                    "gold_idx": options.index(gold) if hit else None,
                    "gold_in_list": hit,
                    "miss_reason": None if hit else "retrieval_miss",
                }
