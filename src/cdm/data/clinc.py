"""CLINC150 (Larson et al., 2019): 150 intents in 10 domains, plus out-of-scope."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources

from cdm.data.lists import LabelSpace, render_label


@dataclass
class BaseItems:
    base_ids: list[str]
    texts: list[str]
    gold: list[int]  # index into the label space


def load_domains(filename: str) -> dict[str, str]:
    """intent id -> domain, from the packaged copy of CLINC's domains.json."""
    raw = json.loads(resources.files("cdm.data.resources").joinpath(filename).read_text())
    return {intent: dom for dom, intents in raw["domains"].items() for intent in intents}


def load_clinc150(cfg: dict) -> tuple[BaseItems, LabelSpace]:
    from datasets import load_dataset

    ds = load_dataset(cfg["hf_id"], cfg["hf_config"], revision=cfg["hf_revision"])
    split = ds[cfg["source_split"]]
    names = split.features["intent"].names
    domain_of = load_domains(cfg["domains_file"])
    excluded = set(cfg.get("exclude_labels", []))
    ids = sorted(n for n in names if n not in excluded)
    missing = set(ids) - set(domain_of)
    if missing:
        raise ValueError(f"intents without a domain: {sorted(missing)}")
    space = LabelSpace(
        ids=tuple(ids),
        labels=tuple(render_label(i, cfg.get("label_overrides")) for i in ids),
        domains=tuple(domain_of[i] for i in ids),
    )
    index = space.position()
    items = BaseItems([], [], [])
    for row_no, row in enumerate(split):
        intent = names[row["intent"]]
        if intent in excluded:
            continue
        items.base_ids.append(f"clinc150:{cfg['source_split']}:{row_no}")
        items.texts.append(row["text"])
        items.gold.append(index[intent])
    return items, space
