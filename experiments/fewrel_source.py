"""Pin FewRel 1.0 train_wiki and reserve disjoint relation-classification panels.

Run `python experiments/fewrel_source.py --download` once from a fresh checkout.
Subsequent runs check all files offline and refuse to overwrite a changed freeze.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/logits/_prep/fewrel-v1/source"
REVISION = "278a2315d2138810a379cd8d5718914dc56e2582"
URL = f"https://raw.githubusercontent.com/thunlp/FewRel/{REVISION}"
SEED = 20261231
ROLES = {"index": 100, "fit": 8, "cal": 30, "risk": 16, "test": 46}
CELLS = tuple(f"{k}/{method}" for k in (5, 10, 20) for method in ("tfidf", "bge"))
FROZEN = {
    "labels.json": "78665e38c5b357c03db411db6603ffec06c318a7da26b1b3f649b6f21d9bce86",
    "roles.jsonl": "57b54238bd81779f24a4c3890d294c9c8a182422c9721ab0b791d0b0c03a7916",
}
# Size and Git blob from the repository tree, plus SHA-256 of the full raw file.
FILES = {
    "data/train_wiki.json": (
        14298985,
        "4fee283724b455bab1fcbf76bfdef02283bb44f5",
        "8e9e58a05d559be773cbe18a8d4a16ba17e6d397663f9f05a056f894a94b92c1",
    ),
    "data/pid2name.json": (
        80278,
        "00b632be58e00b5337c054ac8a46bda1f4c27b0e",
        "eeedd25512a8e4c2bc06b78009836d27de81807bcba6ed929debd5cd713c07ea",
    ),
    "LICENSE": (
        1062,
        "6fec9b6238e7b4f2037aefcf4110821a2fd16c70",
        "101669c6396d156750c0169a32e27b3b68eba95802aa9a1aa2aa3db5143bee76",
    ),
}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def write_once(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path.name} changed, use a separate study version")
        return
    with path.open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(data)


def source_bytes(name: str, download: bool) -> bytes:
    path = OUT / Path(name).name
    size, blob, sha = FILES[name]
    if path.exists():
        body = path.read_bytes()
    elif download:
        with urllib.request.urlopen(f"{URL}/{name}", timeout=90) as response:
            body = response.read(size + 1)
    else:
        raise FileNotFoundError(f"Missing {path.name}. Use --download to fetch pinned inputs.")
    if (
        len(body) != size
        or hashlib.sha256(body).hexdigest() != sha
        or hashlib.sha1(f"blob {size}\0".encode() + body, usedforsecurity=False).hexdigest() != blob
    ):
        raise ValueError(f"{path.name} does not match {REVISION}")
    if not path.exists():
        write_once(path, body)
    return body


@dataclass(frozen=True)
class Example:
    text: str
    h_id: str
    t_id: str
    gold: str
    sentence: str
    names: tuple[str, str]
    template: str
    exclusions: tuple[str, ...]

    @classmethod
    def parse(cls, raw: dict, relation: str) -> Example:
        tokens = raw["tokens"]
        if not tokens or any(not isinstance(t, str) for t in tokens):
            raise ValueError("Missing source token")
        if re.search(r"\[/?[HT]\]", " ".join(tokens)):
            raise ValueError("Reserved marker in sentence")
        norm = [canonical(t) for t in tokens]
        rendered, masked = tokens.copy(), tokens.copy()
        occupied = set()
        reasons = set()
        if any(not t.strip() for t in tokens):
            reasons.add("blank_token")
        for role in ("h", "t"):
            name, qid, mentions = raw[role]
            if not canonical(name) or not re.fullmatch(r"Q[1-9]\d*", qid) or not mentions:
                raise ValueError("Invalid source entity")
            if len(mentions) != 1:
                reasons.add("multiple_mentions")
            for span in mentions:
                if (
                    not span
                    or any(type(i) is not int or not 0 <= i < len(tokens) for i in span)
                    or span != list(range(span[0], span[-1] + 1))
                    or not occupied.isdisjoint(span)
                ):
                    raise ValueError("Noncontiguous, out-of-bounds or overlapping entity span")
                occupied.update(span)
                first, last = span[0], span[-1]
                if canonical(name) != "".join(norm[first : last + 1]):
                    raise ValueError("Entity text and source offsets disagree")
                rendered[first] = f"[{role.upper()}] " + rendered[first]
                rendered[last] += f" [/{role.upper()}]"
                masked[first : last + 1] = ["X"] + [""] * (len(span) - 1)
            if len(mentions) == 1:
                span = mentions[0]
                mention = norm[span[0] : span[-1] + 1]
                if sum(norm[j : j + len(span)] == mention for j in range(len(norm))) > 1:
                    reasons.add("repeated_surface")
        h, t = raw["h"], raw["t"]
        names = tuple(sorted((canonical(h[0]), canonical(t[0]))))
        if names[0] == names[1] or h[1] == t[1]:
            reasons.add("self_link")
        return cls(
            " ".join(rendered),
            h[1],
            t[1],
            f"fewrel:{relation}",
            canonical(" ".join(tokens)),
            names,
            re.sub(r"\d+", "0", canonical(" ".join(masked))),
            tuple(sorted(reasons)),
        )

    @property
    def fingerprints(self) -> dict:
        return {
            "sentence": self.sentence,
            "qid_pair": tuple(sorted((self.h_id, self.t_id))),
            "name_pair": self.names,
            "masked_template": self.template,
        }

    def as_row(self) -> dict:
        return {
            "base_id": "fewrel:" + digest(self.text),
            "cluster": digest(self.sentence),
            "text": self.text,
            "h_id": self.h_id,
            "t_id": self.t_id,
            "gold": self.gold,
        }


def catalog(corpus: dict, properties: dict) -> dict:
    relations = sorted(corpus)
    if any(not re.fullmatch(r"P[1-9]\d*", k) or k not in properties for k in relations):
        raise ValueError("Unknown property in FewRel source")
    labels = [properties[k][0] for k in relations]
    normalized = {canonical(name) for name in labels}
    if "" in normalized or len(normalized) != len(labels):
        raise ValueError("Missing or colliding relation name")
    return {"ids": [f"fewrel:{k}" for k in relations], "labels": labels}


def isolate(corpus: dict) -> tuple[dict, dict]:
    examples = [Example.parse(raw, relation) for relation, rows in corpus.items() for raw in rows]
    # Count before filtering. Every component with multiple vertices has an
    # incident duplicate key at every vertex, so no traversal or tie-break is needed.
    counts = Counter(pair for ex in examples for pair in ex.fingerprints.items())
    by_relation = defaultdict(list)
    exclusions = Counter()
    for ex in examples:
        reasons = set(ex.exclusions)
        reasons.update(k for k, v in ex.fingerprints.items() if counts[k, v] > 1)
        if reasons:
            exclusions.update(reasons)
        else:
            by_relation[ex.gold].append(ex.as_row())
    eligible = {relation: len(rows) for relation, rows in sorted(by_relation.items())}
    return by_relation, {
        "input_count": len(examples),
        "excluded_count": len(examples) - sum(eligible.values()),
        "exclusion_counts_overlapping": dict(exclusions),
        "eligible_count": sum(eligible.values()),
        "eligible_by_relation": eligible,
    }


def assign(groups: dict, relations: list[str], quotas: dict = ROLES) -> list[dict]:
    selected = []
    for relation in relations:
        entries = groups.get(relation, [])
        if len(entries) < sum(quotas.values()):
            raise ValueError(f"Insufficient eligible cases for {relation}")
        ordered = sorted(entries, key=lambda x: digest(f"{SEED}/role/{x['base_id']}"))
        start = 0
        for split, count in quotas.items():
            for record in ordered[start : start + count]:
                row = dict(record, split=split)
                if split in ("cal", "risk"):
                    key = digest(f"{SEED}/cell/{row['base_id']}")
                    row["cell"] = CELLS[int(key, 16) % len(CELLS)]
                selected.append(row)
            start += count
    for field in ("base_id", "cluster", "text"):
        if len({s[field] for s in selected}) != len(selected):
            raise ValueError(f"Duplicate {field} in selected records")
    return sorted(selected, key=lambda s: s["base_id"])


def diagnostics(rows: list[dict], ids: list[str]) -> dict:
    entities = {role: set() for role in ROLES}
    cells = {role: Counter() for role in ("cal", "risk")}
    per_class = Counter((s["gold"], s["split"]) for s in rows)
    for relation in ids:
        for role, count in ROLES.items():
            if per_class[relation, role] != count:
                raise ValueError(f"Incorrect quota {relation}/{role}")
    for record in rows:
        role = record["split"]
        entities[role].update((record["h_id"], record["t_id"]))
        if role in cells:
            cells[role][record["cell"]] += 1
    return {
        "counts": dict(Counter(r["split"] for r in rows)),
        "cells": cells,
        "distinct_entities": {k: len(v) for k, v in entities.items()},
        "shared_entities": {
            f"{k}/{j}": len(entities[k] & entities[j]) for k, j in combinations(ROLES, 2)
        },
        "head_before_tail": sum(r["text"].index("[H]") < r["text"].index("[T]") for r in rows),
    }


def encoded(data) -> bytes:
    return (
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def prepare(download: bool) -> dict:
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = {p: source_bytes(p, download) for p in FILES}
    corpus = json.loads(data["data/train_wiki.json"])
    if len(corpus) != 64 or {len(rows) for rows in corpus.values()} != {700}:
        raise ValueError("Expected 64 relations and 700 instances each")
    labels = catalog(corpus, json.loads(data["data/pid2name.json"]))
    groups, stats = isolate(corpus)
    rows = assign(groups, labels["ids"])
    audit = diagnostics(rows, labels["ids"])
    bodies = {"labels.json": encoded(labels), "roles.jsonl": b"".join(map(encoded, rows))}
    manifest = {
        "dataset": "thunlp/FewRel/train_wiki",
        "revision": REVISION,
        "raw": URL,
        "seed": SEED,
        "source_sha256": {p: v[2] for p, v in FILES.items()},
        "sha256": {p: hashlib.sha256(v).hexdigest() for p, v in bodies.items()},
        "cell_order": CELLS,
        "role_order": list(ROLES),
        "quotas_per_relation": ROLES,
        **stats,
        **audit,
    }
    if manifest["sha256"] != FROZEN:
        raise ValueError("Source or role assignment differs from the frozen FewRel v1 panel")
    for name, body in {**bodies, "manifest.json": encoded(manifest)}.items():
        write_once(OUT / name, body)
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true", help="Fetch missing pinned raw files")
    summary = prepare(cli.parse_args().download)
    print(json.dumps(summary, indent=2))
