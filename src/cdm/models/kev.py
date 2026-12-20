"""Kev decision models (github.com/jaredpalmer/kev, Apache-2.0).

Ported from kev/model.py (``encode``, ``user_tokens``, ``PointerHead``) for one choice
question with options not isolated (every released Kev checkpoint): the row is
``<state> utterance <q> instruction (<opt> label </opt>)... <decide>``, and the logit of an
option is ``k(h_</opt>) . q(h_<decide>) / sqrt(head_dim)``. We store **raw** logits
(temperature 1); the checkpoint's temperature is kept in the head metadata and applied
offline.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cdm.models.request import DecisionRequest

# kev/model.py: delimiter tokens reused from Qwen's special tokens
SPECIAL = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"]
MAX_STATE, MAX_BRANCH = 384, 1024  # kev/model.py training context (encode's defaults)
SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


class ContextOverflow(ValueError):
    pass


@dataclass(frozen=True)
class EncodedRow:
    ids: list[int]
    decide: int  # index of <decide> in ids
    opts: list[int]  # index of each option's </opt>

    @property
    def positions(self) -> list[int]:
        return [self.decide, *self.opts]


def user_tokens(tok, text: str) -> list[int]:
    """kev.model.user_tokens: caller text can never produce delimiter tokens."""
    return tok(SPECIAL_RE.sub(r"<¦\1¦>", text), add_special_tokens=False).input_ids


def encode(
    tok, req: DecisionRequest, max_state: int = MAX_STATE, max_branch: int = MAX_BRANCH
) -> EncodedRow:
    """kev.model.encode (strict, option_isolation=False) for one question, as a causal row."""
    state = user_tokens(tok, req.state)
    if len(state) + 1 > max_state:
        raise ContextOverflow(f"state exceeds {max_state} tokens: {len(state) + 1}")
    s_id, q_id, o_id, c_id, d_id = (tok.convert_tokens_to_ids(t) for t in SPECIAL)
    row = [s_id, *state]
    instr = [q_id, *user_tokens(tok, req.instruction)]
    spans = [[o_id, *user_tokens(tok, o), c_id] for o in req.options]
    branch = instr + [t for sp in spans for t in sp] + [d_id]
    if len(branch) > max_branch - len(row):
        raise ContextOverflow(
            f"branch too long: {len(branch)} tokens with a {len(row)}-token state"
        )
    ends, cursor = [], len(row) + len(instr)
    for sp in spans:
        cursor += len(sp)
        ends.append(cursor - 1)
    ids = row + branch
    return EncodedRow(ids=ids, decide=len(ids) - 1, opts=ends)


@dataclass
class PointerHead:
    """fp32 pointer head; ``temperature`` is metadata only (logits are returned raw)."""

    q_w: np.ndarray
    q_b: np.ndarray
    k_w: np.ndarray
    k_b: np.ndarray
    temperature: float
    head_dim: int

    @classmethod
    def from_kev_head_pt(cls, path: str | Path) -> PointerHead:
        import torch

        meta = torch.load(path, map_location="cpu", weights_only=True)
        if meta.get("option_isolation"):
            raise ValueError("option-isolated checkpoints are not supported")
        if meta.get("special_embeddings"):
            raise ValueError("checkpoints with trained token embeddings are not supported")
        h = {k: v.float().numpy() for k, v in meta["head"].items()}
        return cls(
            h["q.weight"],
            h["q.bias"],
            h["k.weight"],
            h["k.bias"],
            float(meta.get("temperature", 1.0)),
            int(meta.get("head_dim", 256)),
        )

    def logits(self, h: np.ndarray) -> np.ndarray:
        """``h``: (1 + K, d) float32 hidden states at [<decide>, </opt>...] -> (K,) raw logits."""
        h = np.asarray(h, dtype=np.float32)
        q = h[0] @ self.q_w.T + self.q_b
        k = h[1:] @ self.k_w.T + self.k_b
        return (k @ q) * np.float32(1 / math.sqrt(self.head_dim))
