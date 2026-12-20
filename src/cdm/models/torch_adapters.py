"""PyTorch adapters for the four main systems.

The prompts are built by ``cdm.models.kev`` / ``letters`` / ``glide`` / ``clef``, and the
outputs are raw logits over the offered options. The whole bf16 backbone sits on one GPU.

    adapter = load_torch_adapter(cfg, device="cuda")            # cfg: configs/models/*.yaml
    rows = [adapter.encode(q) for q in requests]
    logits = adapter.score(rows, requests, token_budget=16384)  # one (K,) array per request

GLiDE runs Fastino's own ``glide`` package, with a checked Transformers compatibility patch.
The other three use the transformers Qwen3_5
text backbone with our own readout on top.
"""

from __future__ import annotations

import copy
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from cdm.models import clef, glide, glide_runtime, kev, letters
from cdm.models.request import DecisionRequest


def tokenizer_source(cfg: dict) -> tuple[str, str]:
    """Tokenizer of a model config: ``tokenizer`` when the config names one, else the base
    checkpoint for Kev and the model's own Hub repository for the others."""
    if cfg.get("tokenizer"):
        return cfg["tokenizer"], cfg["tokenizer_revision"]
    if cfg["family"] == "kev":
        return cfg["base"], cfg["base_revision"]
    return cfg["hub_id"], cfg["revision"]


def model_source(cfg: dict) -> str:
    """Directory of the weights: ``local_checkpoint``, or the Hub snapshot at the pinned
    revision."""
    if cfg.get("local_checkpoint"):
        return str(cfg["local_checkpoint"])
    from huggingface_hub import snapshot_download

    return snapshot_download(cfg["hub_id"], revision=cfg["revision"])


def row_batches(rows: list[list[int]], token_budget: int) -> list[list[int]]:
    """Row indices in batches of similar length, each with at most ``token_budget`` padded
    tokens."""
    order = sorted(range(len(rows)), key=lambda i: (len(rows[i]), i))
    out, cur, width = [], [], 0
    for i in order:
        w = max(width, len(rows[i]))
        if cur and w * (len(cur) + 1) > token_budget:
            out.append(cur)
            cur, w = [], len(rows[i])
        cur.append(i)
        width = w
    if cur:
        out.append(cur)
    return out


def pad_id(tok) -> int:
    return tok.pad_token_id if tok.pad_token_id is not None else 0


def check_length(n_tokens: int, limit: int | None) -> None:
    """Refuse a row longer than the model's scoring limit (a model config's
    ``max_score_tokens``). ``ValueError`` is what the runner records as a skipped list."""
    if limit is not None and n_tokens > limit:
        raise ValueError(
            f"ContextOverflow: {n_tokens} tokens exceeds the {limit}-token scoring limit"
        )


def load_model(source: str, device: str, dtype: torch.dtype, with_lm_head: bool):
    """The checkpoint on ``device``: on CUDA the shards go straight onto the GPU."""
    from transformers import AutoModel, AutoModelForImageTextToText

    kwargs: dict = {"dtype": dtype}
    if device == "cuda":
        kwargs["attn_implementation"] = "sdpa"
        kwargs["device_map"] = {"": 0}
    cls = AutoModelForImageTextToText if with_lm_head else AutoModel
    model = cls.from_pretrained(source, **kwargs)
    if device != "cuda":
        model = model.to(device)
    return model.eval().requires_grad_(False)


def merge_lora(model, adapter_dir: Path) -> int:
    """Fold a LoRA adapter into ``model`` in place: ``W + (B @ A) * alpha / r``, computed in
    fp32 and rounded once to the stored dtype. Returns the
    number of merged weights."""
    import json

    from safetensors import safe_open

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if cfg.get("trainable_token_indices"):
        raise ValueError("adapters with trained token embeddings are not supported")
    mult = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
    params = dict(model.named_parameters())
    merged = 0
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as f:
        with torch.no_grad():
            for name in f.keys():
                if name.endswith(".lora_B.weight"):
                    continue
                if not name.endswith(".lora_A.weight"):
                    raise ValueError(f"unexpected adapter tensor {name}")
                stem = name[: -len(".lora_A.weight")]
                target = stem.replace("base_model.model.", "language_model.", 1) + ".weight"
                if target not in params:
                    raise ValueError(f"adapter target without a base weight: {target}")
                a = f.get_tensor(name).float()
                b = f.get_tensor(stem + ".lora_B.weight").float()
                delta = (b @ a) * mult
                p = params[target]
                if tuple(delta.shape) != tuple(p.shape):
                    raise ValueError(
                        f"adapter target {target} is {tuple(p.shape)}, "
                        f"the update is {tuple(delta.shape)}"
                    )
                p.copy_((p.float() + delta.to(p.device)).to(p.dtype))
                merged += 1
    return merged


def load_backbone(cfg: dict, source: str, device: str, dtype: torch.dtype):
    """The weights behind ``source``. A snapshot that holds a LoRA adapter instead of a full
    checkpoint (kev-4b) is folded into its base model, pinned by ``base`` / ``base_revision``."""
    if (Path(source) / "config.json").exists():
        return load_model(source, device, dtype, False)
    adapter = Path(source)
    if not (adapter / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"{source}: neither config.json nor adapter_model.safetensors")
    from huggingface_hub import snapshot_download

    base = cfg.get("local_base") or snapshot_download(cfg["base"], revision=cfg["base_revision"])
    model = load_model(base, device, dtype, False)
    merge_lora(model, adapter)
    return model


def text_backbone(model):
    """The text stack of a multimodal checkpoint (or the model itself when it is text-only)."""
    inner = getattr(model, "model", model)
    return getattr(inner, "language_model", inner)


class CausalBackbone:
    """Final-norm hidden states of right-padded token rows, in batches under a token budget.

    Pads sit after every real token and are masked, so they never change a real token's state
    (the padding convention Kev's own torch path uses for the hybrid Qwen3_5 backbones).
    """

    def __init__(self, model, pad: int, device: str):
        self.model, self.pad, self.device = model, pad, device

    def forward(self, rows: list[list[int]], token_budget: int) -> list[torch.Tensor]:
        """-> one ``(L_i, d)`` tensor per row, on the device, in the checkpoint's dtype."""
        out: list[torch.Tensor | None] = [None] * len(rows)
        for group in row_batches(rows, token_budget):
            self.run_group(rows, group, out)
        return out

    def run_group(self, rows: list[list[int]], group: list[int], out: list) -> None:
        """One padded batch. If the GPU runs out of memory, the batch is halved and retried,
        so one long chunk never costs the whole run."""
        width = max(len(rows[i]) for i in group)
        ids = torch.full((len(group), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(group), width), dtype=torch.long)
        for j, i in enumerate(group):
            ids[j, : len(rows[i])] = torch.tensor(rows[i])
            mask[j, : len(rows[i])] = 1
        oom = False
        try:
            with torch.inference_mode():
                h = self.model(
                    input_ids=ids.to(self.device),
                    attention_mask=mask.to(self.device),
                    use_cache=False,
                ).last_hidden_state
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            # The retry runs outside the ``except`` block on purpose: while an exception is
            # being handled its traceback keeps the failed forward's tensors alive, and the
            # smaller batch runs out of memory again.
            if len(group) == 1:
                raise RuntimeError(f"out of GPU memory for one row of {len(rows[group[0]])} tokens")
            torch.cuda.empty_cache()
            half = len(group) // 2
            self.run_group(rows, group[:half], out)
            self.run_group(rows, group[half:], out)
            return
        for j, i in enumerate(group):
            out[i] = h[j, : len(rows[i])]


class KevTorchAdapter:
    """Kev: one causal row per question; the logit of an option is k(h_</opt>) . q(h_<decide>)."""

    family = "kev"

    def __init__(
        self,
        source: str,
        tok,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        cfg: dict | None = None,
    ):
        self.tok = tok
        head = kev.PointerHead.from_kev_head_pt(Path(source) / "head.pt")
        self.temperature = head.temperature
        self.scale = 1.0 / math.sqrt(head.head_dim)
        self.q_w = torch.tensor(head.q_w, device=device)
        self.q_b = torch.tensor(head.q_b, device=device)
        self.k_w = torch.tensor(head.k_w, device=device)
        self.k_b = torch.tensor(head.k_b, device=device)
        if cfg is None:
            model = load_model(source, device, dtype, False)
        else:
            model = load_backbone(cfg, source, device, dtype)
        self.backbone = CausalBackbone(model, pad_id(tok), device)

    def encode(self, req: DecisionRequest) -> kev.EncodedRow:
        return kev.encode(self.tok, req)

    def score(self, encs: list[kev.EncodedRow], reqs: list[DecisionRequest], token_budget: int):
        hs = self.backbone.forward([e.ids for e in encs], token_budget)
        out = []
        for e, h in zip(encs, hs, strict=True):
            g = h[torch.tensor(e.positions, device=h.device)].float()
            q = g[0] @ self.q_w.T + self.q_b
            k = g[1:] @ self.k_w.T + self.k_b
            out.append(((k @ q) * self.scale).cpu().numpy())
        return out


class LetterTorchAdapter:
    """Letter readout (A-T) of the last token's final-norm state, raw logits, no head."""

    family = "letters"
    temperature = 1.0

    def __init__(
        self,
        source: str,
        tok,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_tokens: int | None = None,
    ):
        self.tok = tok
        self.max_tokens = max_tokens
        model = load_model(source, device, dtype, True)
        self.source_model = model
        self.backbone = CausalBackbone(text_backbone(model), pad_id(tok), device)
        rows = model.get_output_embeddings().weight[letters.letter_token_ids(tok)]
        self.w = rows.detach().float()

    def encode(self, req: DecisionRequest) -> kev.EncodedRow:
        enc = letters.encode(self.tok, req)
        check_length(len(enc.ids), self.max_tokens)
        return enc

    def score(self, encs: list[kev.EncodedRow], reqs: list[DecisionRequest], token_budget: int):
        hs = self.backbone.forward([e.ids for e in encs], token_budget)
        return [
            (h[-1].float() @ self.w[: len(q.options)].T).cpu().numpy()
            for q, h in zip(reqs, hs, strict=True)
        ]


class GlideTorchAdapter:
    """GLiDE through Fastino's ``glide`` package: bidirectional attention, 255-way readout.

    Only the pinned text runtime is loaded from the checkpoint.
    """

    family = "glide"

    def __init__(
        self,
        source: str,
        cfg: dict,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        token_budget: int = 16384,
        max_tokens: int | None = None,
    ):
        self.max_tokens = max_tokens
        self.runtime = tempfile.TemporaryDirectory(prefix="cdm-glide-")
        glide_runtime.prepare(Path(source), Path(self.runtime.name))
        sys.path.insert(0, self.runtime.name)
        from glide.model import Glide

        self.model = Glide.from_pretrained(
            source, device=device, dtype=dtype, vision=False, token_budget=token_budget
        )
        self.tok = self.model.tokenizer
        dc = glide.load_decision_config(
            Path(source) / "decision_config.json", cfg.get("midloop_override")
        )
        self.prompter = glide.GlidePrompter(self.tok, dc["codes"])
        self.temperature = float(dc.get("temperature", 1.0))

    def encode(self, req: DecisionRequest) -> kev.EncodedRow:
        enc = glide.encode(self.tok, self.prompter, req)
        check_length(len(enc.ids), self.max_tokens)
        return enc

    def score(self, encs: list[kev.EncodedRow], reqs: list[DecisionRequest], token_budget: int):
        self.model.token_budget = (
            token_budget  # padded tokens per micro-batch inside the vendor code
        )
        rows = self.model._logits([e.ids for e in encs], [None] * len(encs))
        return [
            np.asarray(row[: len(q.options)], dtype=np.float32)
            for row, q in zip(rows, reqs, strict=True)
        ]


class ClefTorchAdapter:
    """Clef: the Qwen3.8 backbone's states for the whole row into Cloudflare's joint schema head."""

    family = "clef"
    temperature = 1.0

    def __init__(
        self,
        source: str,
        tok,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_tokens: int | None = None,
    ):
        self.max_tokens = max_tokens
        model = load_model(source, device, dtype, True)
        self.source_model = model
        self.backbone = CausalBackbone(text_backbone(model), pad_id(tok), device)
        emb = model.get_output_embeddings().weight

        def lm_head_rows(token_ids):
            rows = emb[torch.as_tensor(np.asarray(token_ids), device=emb.device)]
            return rows.detach().float().cpu().numpy()

        self.head = clef.ClefHead(Path(source), tok, lm_head_rows, device=device)
        self.encoded: dict[str, object] = {}
        self.release_head = None
        self.embedding_weight = emb
        self.release_logits = None

    def enable_precision_check(self):
        # The primary calculation remains fp32, as in the paired pilot.
        self.release_head = copy.deepcopy(self.head.head).to(self.embedding_weight.dtype).eval()

    def release_readout(self, req, hidden):
        record = self.encoded[req.item_id]
        ids = torch.as_tensor([list(record.input_ids)], device=hidden.device)
        mask = torch.ones_like(ids)
        with torch.inference_mode():
            scores = self.release_head(
                hidden.unsqueeze(0), ids, mask, [record], self.embedding_weight
            )[0][0]
        mapping = dict(zip(record.questions[0].option_ids, scores.float().tolist(), strict=True))
        return np.array([mapping[x] for x in req.options], dtype=np.float32)

    def encode(self, req: DecisionRequest) -> kev.EncodedRow:
        enc = self.head.encode(req)
        row = clef.encoded_row(enc)
        check_length(len(row.ids), self.max_tokens)
        self.encoded[req.item_id] = enc
        return row

    def score(self, encs: list[kev.EncodedRow], reqs: list[DecisionRequest], token_budget: int):
        hs = self.backbone.forward([e.ids for e in encs], token_budget)
        if self.release_head is not None:
            self.release_logits = [
                self.release_readout(q, h) for q, h in zip(reqs, hs, strict=True)
            ]
        return [
            self.head.logits(self.encoded[q.item_id], h.float().cpu().numpy(), q)
            for q, h in zip(reqs, hs, strict=True)
        ]


def load_torch_adapter(
    cfg: dict,
    device: str = "cuda",
    dtype: torch.dtype | None = None,
    token_budget: int = 16384,
):
    """Adapter for a model config (``configs/models/*.yaml``). bf16 on CUDA, fp32 elsewhere."""
    dtype = dtype or (torch.bfloat16 if device == "cuda" else torch.float32)
    source = model_source(cfg)
    if cfg["family"] == "laya":
        from cdm.models.laya import LayaAdapter

        return LayaAdapter.from_path(source, device)
    if cfg["family"] == "glide":
        return GlideTorchAdapter(
            source, cfg, device, dtype, token_budget, cfg.get("max_score_tokens")
        )
    from transformers import AutoTokenizer

    name, rev = tokenizer_source(cfg)
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    if cfg["family"] == "kev":
        return KevTorchAdapter(source, tok, device, dtype, cfg)
    limit = cfg.get("max_score_tokens")
    if cfg["family"] == "letters":
        return LetterTorchAdapter(source, tok, device, dtype, limit)
    if cfg["family"] == "clef":
        return ClefTorchAdapter(source, tok, device, dtype, limit)
    raise ValueError(f"unknown family {cfg['family']!r}")
