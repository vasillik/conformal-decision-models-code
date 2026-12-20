"""One native Karpo choice per frozen list. No label metadata reaches the Decider."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


def payload(request):
    if request.gold_idx is not None or len(set(request.options)) != len(request.options):
        raise ValueError("Expected masked target and unique option texts")
    choice = dict(
        type="choice", instructions=request.instruction, criteria=dict.fromkeys(request.options)
    )
    return {"state": request.state, "questions": {"q": choice}}


@dataclass
class KarpoInput:
    part: object

    @property
    def ids(self):
        return self.part.input_ids.tolist()


class KarpoAdapter:
    def __init__(self, decider):
        self.decider = decider

    @classmethod
    def text_only(cls, directory):
        """Use the package's block encoder without importing CUDA modules on macOS."""
        from karpo_decision.config import DecisionConfig
        from karpo_decision.encoding import Encoder
        from karpo_decision.templates import template
        from transformers import AutoTokenizer

        cfg = DecisionConfig.load(directory)
        tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        proc = SimpleNamespace(
            tokenizer=tok, apply_chat_template=tok.apply_chat_template, vision=None
        )
        encoder = Encoder(proc, cfg.codes, template(cfg.template), cfg.marker)
        return cls(SimpleNamespace(plan=lambda body: encoder.plan(body, 32768)))

    def encode(self, request):
        (part,) = self.decider.plan(payload(request))
        if (
            part.keys != ("q",)
            or part.counts != (len(request.options),)
            or part.markers.tolist() != [part.length - 1]
        ):
            raise ValueError("Unexpected Karpo readout positions or option count")
        return KarpoInput(part)

    def score(self, encoded, requests, token_budget):
        self.decider.token_budget = token_budget
        logits = self.decider.question_logits(
            [payload(q) for q in requests], plans=[[e.part] for e in encoded]
        )
        scores = []
        for row, q in zip(logits, requests, strict=True):
            z = row["q"].numpy()
            if z.dtype != np.float32 or z.shape != (len(q.options),) or not np.isfinite(z).all():
                raise ValueError("Invalid native logits")
            scores.append(z)
        return scores
