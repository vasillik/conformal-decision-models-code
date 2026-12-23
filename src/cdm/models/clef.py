"""Clef (Cloudflare/clef, Apache-2.0): Qwen3.8-27B backbone (merged) + a joint schema head.

The record encoder and the head are Cloudflare's own code (``joint_schema_model.py`` from
the pinned revision, loaded from the checkpoint after a hash check): the adapter supplies
the backbone's final-norm hidden states for every token, and ``JointSchemaHead`` turns them
into one logit per option. The head reads the hidden
states of the whole sequence (its memory), mean-pooled spans of the question and of each
option, and the output-embedding (LM head) rows of each option's tokens.

Differences from Clef's release path, by choice:
- the head runs in float32 on the bf16 backbone states (the release casts the head to bf16);
- only the LM-head rows of the option tokens are read; ``input_ids`` passed to the head
  index that small matrix (the head uses ``input_ids`` for nothing else).

Clef sorts a choice question's options by name before building its prompt
(``question_options``), so the list's option order does not reach the model; logits are
mapped back to the request's order.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from cdm.models.kev import EncodedRow
from cdm.models.request import DecisionRequest

MAX_LENGTH = 16384  # joint_schema_model.encode_record default


def load_vendor_module(path: Path):
    recorded = "0e304cf7c6500e8bb59bef7e2afd2c6373f82596dfb3b57d1aa93c175e2dc3a3"
    if sha256(path) != recorded:
        raise ValueError("joint_schema_model.py differs from the pinned reference")
    name = "clef_joint_schema_model"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve annotations through sys.modules
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ClefHead:
    def __init__(self, root: Path, tok, lm_head_rows, device: str = "cpu"):
        """``lm_head_rows(token_ids) -> np.ndarray (n, d)``: LM-head rows by token id."""
        import torch
        from safetensors.torch import load_file

        self.torch = torch
        self.tok = tok
        self.device = device
        self.code_path = root / "joint_schema_model.py"
        self.m = load_vendor_module(self.code_path)
        cfg = json.loads((root / "joint_head_config.json").read_text())
        head = self.m.JointSchemaHead(**cfg)
        head.load_state_dict(load_file(root / "joint_head.safetensors"), strict=True)
        self.head = head.float().eval().to(device)
        self.lm_head_rows = lm_head_rows

    def record(self, req: DecisionRequest) -> dict:
        crit = {o: None for o in req.options}
        if len(crit) != len(req.options):
            raise ValueError("duplicate option labels")
        question = {"type": "choice", "instructions": req.instruction, "criteria": crit}
        return {"state": req.state, "questions": {"q": question}}

    def encode(self, req: DecisionRequest):
        return self.m.encode_record(self.tok, self.record(req), max_length=MAX_LENGTH)

    def logits(self, encoded, states: np.ndarray, req: DecisionRequest) -> np.ndarray:
        """``states``: (L, d) final-norm hidden states of the row -> raw logits in the
        request's option order."""
        torch = self.torch
        q = encoded.questions[0]
        ids = list(encoded.input_ids)
        span_tokens = sorted({ids[t] for a, b in q.option_spans for t in range(a, b)})
        local = {tok: i for i, tok in enumerate(span_tokens)}
        remapped = [local.get(t, 0) for t in ids]
        rows = torch.from_numpy(
            np.asarray(self.lm_head_rows(np.array(span_tokens)), dtype=np.float32)
        ).to(self.device)
        hidden = torch.from_numpy(np.asarray(states, dtype=np.float32))[None].to(self.device)
        with torch.inference_mode():
            out = self.head(
                hidden,
                torch.tensor([remapped], device=self.device),
                torch.ones((1, len(ids)), dtype=torch.long, device=self.device),
                [encoded],
                rows,
            )[0][0]
        by_id = dict(zip(q.option_ids, out.float().cpu().numpy().tolist(), strict=True))
        return np.array([by_id[o] for o in req.options], dtype=np.float32)


def encoded_row(encoded) -> EncodedRow:
    """Row for the runner; Clef reads every position, so ``positions`` are unused."""
    ids = [int(t) for t in encoded.input_ids]
    return EncodedRow(ids=ids, decide=len(ids) - 1, opts=[])
