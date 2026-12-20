"""BANKING77 (Casanueva et al., 2020): 77 fine-grained intents of one banking domain."""

from __future__ import annotations

from cdm.data.clinc import BaseItems
from cdm.data.lists import LabelSpace, render_label


def load_banking77(cfg: dict) -> tuple[BaseItems, LabelSpace]:
    """Base items: the published test split (77 intents x 40 utterances). Single domain, so
    the label space has no domains (confusable distractors come from label embeddings)."""
    from datasets import load_dataset

    ds = load_dataset(cfg["hf_id"], revision=cfg["hf_revision"])
    split = ds[cfg["source_split"]]
    names = split.features["label"].names
    ids = sorted(names)
    space = LabelSpace(
        ids=tuple(ids),
        labels=tuple(render_label(i, cfg.get("label_overrides")) for i in ids),
        domains=None,
    )
    index = space.position()
    items = BaseItems([], [], [])
    for row_no, row in enumerate(split):
        items.base_ids.append(f"banking77:{cfg['source_split']}:{row_no}")
        items.texts.append(row["text"])
        items.gold.append(index[names[row["label"]]])
    return items, space
