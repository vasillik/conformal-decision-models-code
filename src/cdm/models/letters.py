"""Letter-logit readout for chat LLMs without a decision head as in arXiv:2402.14418.

The request becomes one user turn listing the options as "A. label" ... "T. label"; the
chat template is rendered with thinking disabled, so the next token is the answer. The
logits of the offered letters are read at the last position (LM-head rows of the letters
only) and stored raw; the softmax over the K offered letters is taken later.
"""

from __future__ import annotations

import string

import numpy as np

from cdm.models.kev import EncodedRow
from cdm.models.request import DecisionRequest

LETTERS = string.ascii_uppercase[:20]  # A..T: K <= 20
PROMPT_VERSION = "letters-v1"


def user_message(req: DecisionRequest) -> str:
    if len(req.options) > len(LETTERS):
        raise ValueError(f"{len(req.options)} options; the letter readout supports {len(LETTERS)}")
    lines = [req.instruction, "", f"Request: {req.state}", "", "Options:"]
    lines += [f"{LETTERS[i]}. {o}" for i, o in enumerate(req.options)]
    lines += ["", "Answer with the letter of the correct option only."]
    return "\n".join(lines)


def letter_token_ids(tok) -> list[int]:
    ids = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(i) != 1 for i in ids):
        raise ValueError("this tokenizer does not encode every letter A-T as one token")
    return [i[0] for i in ids]


def encode(tok, req: DecisionRequest) -> EncodedRow:
    """Chat-template ids; the readout position is the last token. ``opts`` is unused."""
    ids = tok.apply_chat_template(
        [{"role": "user", "content": user_message(req)}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if hasattr(ids, "input_ids"):  # transformers may return a BatchEncoding
        ids = ids["input_ids"]
    ids = [int(t) for t in ids]
    return EncodedRow(ids=ids, decide=len(ids) - 1, opts=[])


class LetterReadout:
    """Raw logits of the offered letters from the final-norm hidden state of the last token."""

    def __init__(self, letter_rows: np.ndarray):
        self.w = np.asarray(letter_rows, dtype=np.float32)  # (20, d): LM-head rows of A..T

    def logits(self, h: np.ndarray, k: int) -> np.ndarray:
        """``h``: (1, d) hidden state at the last position -> (k,) logits of A.. letter k."""
        return (np.asarray(h, dtype=np.float32)[0] @ self.w[:k].T).astype(np.float32)
