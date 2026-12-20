"""English Laya-421M, pinned classic ModernBERT decision encoder.

The stored logits come from the choice scorer before the release API divides by
the option-count temperature and rounds probabilities. No Vega dependency.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from cdm.models.kev import ContextOverflow, EncodedRow
from cdm.models.request import DecisionRequest

REVISION = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
HEAD_MAX_LEN = 384
MAX_LEN = 512
TOKENIZER = ("tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")
SHA256 = {
    "rl_common.py": "8d83611d480c971d640a7b7d3aa2f2219c5e8455e9cc2329fd073681bd8be23e",
    "rl_agent_api.py": "be3b46819c9999c3ef88e0f2ecf6d3ab1cdfed1d9a8b466fc89811e34d44031b",
    "rl_agent_config.json": "ae287b56bbcf5f8c4f4541ae9dfd00c914c4c48b940b8398c3058af37ba92bbd",
    "encoder/config.json": "bf3ab80598fdccf414855a2ce80f22859e4492d06ca8a62ddd1cfb63972f8979",
    TOKENIZER[0]: "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
    TOKENIZER[1]: "50044de60daaa73df97d262e15a40d4faf0160e7d742df64b377877a1320dd12",
    "model.safetensors": "891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c",
}


def verify(source: Path, names):
    for name in names:
        with (source / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256[name]:
                raise ValueError(f"{name} does not match the reviewed Laya release {REVISION}")


def vendor_module(source: Path, name: str):
    """Only import locally reviewed model sources with pinned checksums."""
    file = name + ".py"
    verify(source, [file])
    spec = importlib.util.spec_from_file_location(name, source / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LayaEncoder:
    """Exact vendor choice format with explicit rejection of any truncation."""

    def __init__(self, tok):
        self.head_max_len = HEAD_MAX_LEN
        self.tok = tok
        self.label_ids = lru_cache(maxsize=4096)(self.token_ids)

    @staticmethod
    def tokenizer(source):
        from transformers import AutoTokenizer

        verify(Path(source), TOKENIZER)
        return AutoTokenizer.from_pretrained(Path(source) / "tokenizer", local_files_only=True)

    @classmethod
    def from_path(cls, source: str):
        return cls(cls.tokenizer(source))

    def token_ids(self, text):
        return self.tok(text.replace(self.tok.mask_token, " "), add_special_tokens=False).input_ids

    def encode(self, req: DecisionRequest) -> EncodedRow:
        if len(req.options) < 2 or len(set(req.options)) != len(req.options):
            raise ValueError("Laya needs at least two distinct choice labels")
        head = self.label_ids("choice question: " + req.instruction)
        ids = [self.tok.cls_token_id, *head, self.tok.sep_token_id]
        markers = []
        seen = set()
        for option in req.options:
            label = self.label_ids(" " + option)
            if len(label) > 48:
                raise ContextOverflow("Laya option exceeds 48 tokens")
            if not option.strip() or not label or tuple(label) in seen:
                raise ValueError("Laya choice labels must be distinct after encoding")
            seen.add(tuple(label))
            markers.append(len(ids))
            ids.extend([self.tok.mask_token_id, *label])
        if len(ids) - len(head) - 2 + max(16, len(head)) > self.head_max_len:
            raise ContextOverflow(f"Laya question exceeds head budget {self.head_max_len}")
        ids.extend([self.tok.sep_token_id, *self.token_ids(req.state), self.tok.sep_token_id])
        if len(ids) > MAX_LEN:
            raise ContextOverflow(f"Laya input exceeds context {MAX_LEN}")
        # CLS is the pooled state. The option scorer reads the MASK markers.
        return EncodedRow(ids=ids, decide=0, opts=markers)


class LayaAdapter(LayaEncoder):
    family = "laya"
    temperature = 1.0

    def __init__(self, tok, model, device, source):
        import torch

        super().__init__(tok)
        self.model = model
        self.source = Path(source)
        self.device = torch.device(device)
        self.amp_dtype = torch.bfloat16
        if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] < 8:
            self.amp_dtype = torch.float16

    @classmethod
    def from_path(cls, source: str, device: str):
        from safetensors.torch import load_file

        path = Path(source)
        verify(path, ["rl_agent_config.json", "encoder/config.json", "model.safetensors"])
        vendor = vendor_module(path, "rl_common")
        cfg = json.loads((path / "rl_agent_config.json").read_text())
        model = vendor.build_model(cfg, encoder_dir=str(path / "encoder"))
        model.load_state_dict(load_file(path / "model.safetensors"), strict=True)
        model.encoder.config.reference_compile = False
        return cls(cls.tokenizer(path), model.eval().requires_grad_(False).to(device), device, path)

    def score(
        self, encs: list[EncodedRow], reqs: list[DecisionRequest], token_budget: int
    ) -> list[np.ndarray]:
        import torch

        from cdm.models.torch_adapters import row_batches

        if token_budget < 1:
            raise ValueError("token budget must be positive")
        for enc, req in zip(encs, reqs, strict=True):
            if len(enc.opts) != len(req.options):
                raise ValueError(f"option count mismatch for {req.item_id}")
        groups = row_batches([e.ids for e in encs], token_budget)
        outputs = [None] * len(encs)
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.device.type == "cuda",
            ),
        ):
            for group in groups:
                for start in range(0, len(group), 256):
                    idx = group[start : start + 256]
                    batch = self.score_batch([encs[i] for i in idx])
                    for i, z in zip(idx, batch, strict=True):
                        outputs[i] = z[: len(encs[i].opts)].copy()
        return outputs

    def score_batch(self, batch):
        import torch

        n = len(batch)
        ids = np.full((n, max(len(e.ids) for e in batch)), self.tok.pad_token_id, dtype=np.int64)
        attention = np.zeros_like(ids)
        pos = np.zeros((n, max(len(e.opts) for e in batch)), dtype=np.int64)
        mask = np.zeros(pos.shape, dtype=bool)
        for i, e in enumerate(batch):
            ids[i, : len(e.ids)] = e.ids
            attention[i, : len(e.ids)] = 1
            pos[i, : len(e.opts)] = e.opts
            mask[i, : len(e.opts)] = True
        tensors = [torch.from_numpy(a).to(self.device) for a in (ids, attention, pos, mask)]
        choice = torch.zeros(n, device=self.device, dtype=torch.long)
        logits, _ = self.model(*tensors, choice)
        return logits.float().cpu().numpy()
