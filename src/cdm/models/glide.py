"""GLiDE text prompts and option scores, adapted from Fastino's GLiDE-27B.

One prompt per question: the chat-template user turn with "Context / Question / Options
(A) label ...", then an assistant turn with an empty thought ending in "Answer: (". The
final "(" token's hidden state goes through a 255-way linear readout; the logits of the
offered codes are stored raw (GLiDE's temperature is 1.0). The backbone runs with
bidirectional full-attention layers and, for GLiDE-27B, recurrent depth (``midloop``),
which the runner configuration carries (``attention``, ``recurrence``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cdm.models.kev import EncodedRow
from cdm.models.request import DecisionRequest

REASONING_EFFORT = "medium"
ANSWER_CUE = "Answer: ("
BODY_TAIL = "\n\nThink it through briefly, then answer with the option letter only."


class GlidePrompter:
    """glide/prompt.py ``Prompter`` for choice questions whose options have no descriptions."""

    def __init__(self, tok, codes: list[str]):
        self.tok, self.codes = tok, list(codes)
        mark = "\x00BODY\x00"
        chat = self.chat(mark)
        self.pre, post = chat.split(mark)
        self.post = post + self.opener(chat) + "\n</think>\n\n" + ANSWER_CUE

    def chat(self, body: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": body}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=True,
            reasoning_effort=REASONING_EFFORT,
        )

    def opener(self, chat: str) -> str:
        if chat.rstrip().endswith("<think>"):
            return ""
        return "<think>\n" if "<think>" in self.tok.get_vocab() else ""

    def body(self, state: str, instruction: str, options: tuple[str, ...]) -> str:
        if len(options) > len(self.codes):
            raise ValueError(f"{len(options)} options; GLiDE reads at most {len(self.codes)}")
        lines = [f"({c}) {k}" for c, k in zip(self.codes, options, strict=False)]
        text = f"Context:\n{state}\n\nQuestion: {instruction}\n\nOptions:\n" + "\n".join(lines)
        return text.rstrip() + BODY_TAIL

    def text(self, req: DecisionRequest) -> str:
        body = self.body(req.state, req.instruction, req.options)
        out = self.pre + body + self.post
        full = self.chat(body)
        if out != full + self.opener(full) + "\n</think>\n\n" + ANSWER_CUE:
            raise RuntimeError("cached chat-template wrapper differs from a full template render")
        return out


def load_decision_config(path: str | Path, midloop_override: dict | None = None) -> dict:
    cfg = json.loads(Path(path).read_text())
    if cfg.get("attention_mode") != "noncausal_full_attention" or cfg.get("pooling") != "last":
        raise ValueError(
            f"unsupported GLiDE decision config: {cfg.get('attention_mode')}, {cfg.get('pooling')}"
        )
    if cfg.get("loop"):
        raise ValueError("decision_config 'loop' is not supported (nor by GLiDE's own package)")
    if midloop_override is not None:
        cfg["midloop"] = midloop_override
    mid = cfg.get("midloop")
    if mid:
        if mid.get("strategy", "euler") != "euler" or mid.get("conv", "A") != "A":
            raise ValueError(f"unsupported midloop {mid}")
        if int(mid.get("n_gate") or 0) or int(mid.get("n_lora") or 0):
            raise ValueError("only the parameter-free midloop is supported")
        if not mid.get("blocks"):
            mid["blocks"] = [[int(mid["a"]), int(mid["b"])]]
    return cfg


class GlideReadout:
    def __init__(self, weight: np.ndarray, temperature: float):
        self.w = np.asarray(weight, dtype=np.float32)  # (255, d)
        self.temperature = temperature

    def logits(self, h: np.ndarray, k: int) -> np.ndarray:
        return (np.asarray(h, dtype=np.float32)[0] @ self.w[:k].T).astype(np.float32)


def encode(tok, prompter: GlidePrompter, req: DecisionRequest) -> EncodedRow:
    ids = [int(t) for t in tok(prompter.text(req), add_special_tokens=False)["input_ids"]]
    return EncodedRow(ids=ids, decide=len(ids) - 1, opts=[])
