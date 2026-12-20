"""Each decision request contains a state (the user utterance), one instruction and the
option labels in list order. Each adapter renders it through its native typed interface."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DecisionRequest:
    item_id: str
    state: str
    instruction: str
    options: tuple[str, ...]  # label texts, in the list's option order
    gold_idx: int | None  # absent from a retrieved list, or hidden during inference

    def to_json(self) -> str:
        return json.dumps({**asdict(self), "options": list(self.options)}, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> DecisionRequest:
        d = json.loads(line)
        return cls(d["item_id"], d["state"], d["instruction"], tuple(d["options"]), d["gold_idx"])


def read_rows(path: str | Path) -> Iterator[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def requests_from_rows(
    rows: Iterable[dict], labels: dict[str, str], instruction: str
) -> Iterator[DecisionRequest]:
    """``labels``: label id -> text shown to models (the list builder's label space). A row
    may carry its own ``instruction``."""
    for r in rows:
        yield DecisionRequest(
            item_id=r["item_id"],
            state=r["text"],
            instruction=r.get("instruction", instruction),
            options=tuple(labels[o] for o in r["options"]),
            gold_idx=r["gold_idx"],
        )


def write_requests(requests: Iterable[DecisionRequest], path: str | Path) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for q in requests:
            f.write(q.to_json() + "\n")
            n += 1
    return n


def read_requests(path: str | Path) -> list[DecisionRequest]:
    with open(path, encoding="utf-8") as f:
        return [DecisionRequest.from_json(line) for line in f if line.strip()]
