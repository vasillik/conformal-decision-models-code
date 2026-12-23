"""Preflight on frozen CUDA controls. The default CLI only validates local input panels.

python experiments/adapter_parity.py
python experiments/adapter_parity.py --cuda --model clef --out-dir results/logs/clef-check
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import yaml

from cdm.infer.parity import (
    LARGE,
    ROOT,
    compare,
    limits,
    probabilities,
    read_pack,
    signature,
    violations,
)
from cdm.models.request import DecisionRequest


def requests(rows):
    return [
        DecisionRequest(r["item_id"], r["state"], r["instruction"], tuple(r["options"]), None)
        for r in rows
    ]


def record(req):
    question = {
        "type": "choice",
        "instructions": req.instruction,
        "criteria": dict.fromkeys(req.options),
    }
    return {"state": req.state, "questions": {"q": question}}


def native_clef(adapter, qs, encs, aligned=True):
    """Use Cloudflare's full embedding matrix, bf16 head, and native collator."""
    import torch

    model = adapter.source_model
    dtype = model.get_output_embeddings().weight.dtype
    head = copy.deepcopy(adapter.head.head).to(dtype=dtype)
    module = adapter.head.m
    vendor = module.ClefModel(model, head).eval()
    records = [module.encode_record(adapter.head.tok, record(q), max_length=100000) for q in qs]
    for r, e, q in zip(records, encs, qs, strict=True):
        if list(r.input_ids) != e.ids or list(r.questions[0].option_ids) != sorted(q.options):
            raise ValueError("Clef option sorting or encoding mismatch")
    # Run both precision settings on exactly the same vendor backbone states.
    # This mirrors the released head path, without remapping any embedding rows.
    captured = []
    full_table = model.get_output_embeddings().weight.float()

    def capture_fp32(module, args):
        states, ids, mask, batch_records, _ = args
        captured.append(adapter.head.head(states.float(), ids, mask, batch_records, full_table))

    head.register_forward_pre_hook(capture_fp32)
    from cdm.models.torch_adapters import row_batches

    output, matched = [None] * len(qs), [None] * len(qs)
    groups = (
        row_batches([e.ids for e in encs], 8192)
        if aligned
        else [list(range(i, min(i + 16, len(qs)))) for i in range(0, len(qs), 16)]
    )
    for indices in groups:
        batch = module.collate_records(
            [records[i] for i in indices],
            adapter.backbone.pad,
            torch.device(adapter.backbone.device),
        )
        logits = vendor(batch)
        fp32 = captured.pop()
        for j, parts in enumerate(logits):
            i = indices[j]
            names = records[i].questions[0].option_ids
            lookup = dict(zip(names, parts[0].float().cpu().tolist(), strict=True))
            output[i] = [lookup[name] for name in qs[i].options]
            fp = dict(zip(names, fp32[j][0].float().cpu().tolist(), strict=True))
            matched[i] = [fp[name] for name in qs[i].options]
    return output, {"fp32_logits": matched}


def native_causal(adapter, qs, encs, cfg):
    """Independent padded forward, full vocabulary for Qwen or disk-loaded pointer for Kev."""
    import torch
    from huggingface_hub import hf_hub_download
    from torch.nn import functional as F

    device = adapter.backbone.device
    extra = {}
    if adapter.family == "letters":
        head = adapter.source_model.get_output_embeddings()
        letter_ids = [adapter.tok.convert_tokens_to_ids(chr(65 + i)) for i in range(20)]
        if len(set(letter_ids)) != 20:
            raise ValueError("invalid answer letter tokens")
        mass = []
    else:
        path = (
            Path(cfg["local_checkpoint"]) / "head.pt"
            if cfg.get("local_checkpoint")
            else hf_hub_download(
                cfg["hub_id"], "head.pt", revision=cfg["revision"], local_files_only=True
            )
        )
        meta = torch.load(path, map_location="cpu", weights_only=True)
        weights = {k: v.float().to(device) for k, v in meta["head"].items()}
        if not np.isclose(meta.get("temperature", 1), adapter.temperature):
            raise ValueError("Kev head temperature mismatch")
    out = []
    for start in range(0, len(qs), 32):
        group = encs[start : start + 32]
        tensors = [torch.tensor(x.ids) for x in group]
        ids = torch.nn.utils.rnn.pad_sequence(
            tensors, batch_first=True, padding_value=adapter.backbone.pad
        ).to(device)
        lengths = torch.tensor([len(x.ids) for x in group], device=device)
        mask = (torch.arange(ids.size(1), device=device) < lengths[:, None]).long()
        h = adapter.backbone.model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
        if adapter.family == "letters":
            full = head(h[torch.arange(len(group), device=device), lengths - 1]).float()
            allowed = full[:, letter_ids]
            logz = full.logsumexp(dim=-1)
            for i in range(len(group)):
                k = len(qs[start + i].options)
                logits = allowed[i, :k]
                mass.append(float((logits.logsumexp(0) - logz[i]).exp().item()))
                out.append(logits.cpu().tolist())
        else:
            for i, e in enumerate(group):
                query = F.linear(h[i, e.decide].float(), weights["q.weight"], weights["q.bias"])
                keys = F.linear(h[i, e.opts].float(), weights["k.weight"], weights["k.bias"])
                logits = (keys * query).sum(-1) / query.numel() ** 0.5
                out.append(logits.cpu().tolist())
    if adapter.family == "letters":
        extra["allowed_mass"] = mass
    return out, extra


def native(adapter, rows, qs, encs, cfg):
    if adapter.family == "glide":
        if adapter.temperature != 1.0:
            raise ValueError("GLiDE native parity requires T=1")
        responses = adapter.model.decide_batch([record(q) for q in qs])
        probs = []
        for q, reply, e in zip(qs, responses, encs, strict=True):
            if isinstance(reply, Exception):
                raise reply
            if reply["usage"]["input_tokens"] != len(e.ids):
                raise ValueError("GLiDE prompt mismatch")
            p = reply["answers"]["q"]["probabilities"]
            probs.append([p[x] for x in q.options])
        return probs, {}
    if adapter.family == "clef":
        logits, extra = native_clef(adapter, qs, encs)
    else:
        logits, extra = native_causal(adapter, qs, encs, cfg)
    return probabilities(rows, logits), dict(extra, logits=logits)


def score(adapter, rows, qs, encs, budget):
    logits = adapter.score(encs, qs, budget)
    return probabilities(rows, logits), [np.asarray(z, dtype=float).tolist() for z in logits]


def evaluate(adapter, cfg, pack, report):
    if cfg["family"] != adapter.family or not np.isclose(adapter.temperature, pack["temperature"]):
        raise ValueError("parity model family or temperature mismatch")
    rows = pack["rows"]
    qs = requests(rows)
    encs = [adapter.encode(q) for q in qs]
    for r, e in zip(rows, encs, strict=True):
        if len(e.ids) != r["n_tokens"] or signature(e) != r["token_signature"]:
            raise ValueError(f"input mismatch for {r['item_id']}")
    report.update(
        n=len(rows),
        item_ids=[q.item_id for q in qs],
        temperature=float(adapter.temperature),
        archive_sha256=pack["archive_sha256"],
    )
    # The first hash sample in each cell is also scored alone. This is separate
    # from the edge-biased sample used for the paired/full-batch comparison.
    indices = [
        i
        for i, row in enumerate(rows)
        if row["reason"] == "hash" and rows[i - 1]["reason"] != "hash"
    ]
    sub = [[a[i] for i in indices] for a in (rows, qs, encs)]
    ref, extra = native(adapter, rows, qs, encs, cfg)
    single_ref = [native(adapter, [rows[i]], [qs[i]], [encs[i]], cfg)[0][0] for i in indices]
    rep = compare(sub[0], [ref[i] for i in indices], single_ref)
    bounds = limits(rep)
    report.update(
        single_item_ids=[rows[i]["item_id"] for i in indices],
        reference=extra,
        reference_repeat=rep,
        bounds=bounds,
        reference_probabilities=[list(x) for x in ref],
    )
    if adapter.family == "clef":
        adapter.enable_precision_check()
    probs, logits = score(adapter, rows, qs, encs, 8192)
    if adapter.family == "clef":
        release = probabilities(rows, adapter.release_logits)
    single = [score(adapter, [rows[i]], [qs[i]], [encs[i]], 8192)[0][0] for i in indices]
    repeat, z_repeat = score(adapter, *sub, 8192)
    repeat2, z_repeat2 = score(adapter, *sub, 8192)
    archive = [r["logits"] for r in rows]
    checks = {
        "native": compare(rows, ref, probs),
        "archive": compare(rows, probabilities(rows, archive), probs),
        "single": compare(sub[0], [probs[i] for i in indices], single),
        "repeat": compare(sub[0], repeat, repeat2),
    }
    if adapter.family == "clef":
        aligned = probabilities(rows, extra["fp32_logits"])
        # Preserve the original cross-precision failure explicitly. Require both
        # matched comparisons to pass, plus agreement with the archived pilot.
        cross = checks.pop("native")
        same_states = compare(rows, ref, aligned)
        # Reproduce the original 16-row vendor batches separately. A difference
        # between layouts of the *same* vendor model is a distinct sensitivity.
        alt, alt_head = native_clef(adapter, qs, encs, aligned=False)
        layout_ref = probabilities(rows, alt)
        layout_stats = compare(rows, layout_ref, probs)
        report["batch_diagnostic"] = {
            "original_cross": layout_stats,
            "original_failures": violations(layout_stats, bounds),
            "vendor_bf16": compare(rows, layout_ref, ref),
            "vendor_fp32": compare(rows, probabilities(rows, alt_head["fp32_logits"]), aligned),
            "original_logits": alt,
            "original_fp32": alt_head["fp32_logits"],
        }
        report["precision_diagnostic"] = {
            "release_vs_adapter": cross,
            "matched_cross_failures": violations(cross, bounds),
            "head_only": same_states,
            "bf16_adapter": [list(x) for x in release],
        }
        checks["native"] = cross
        checks["native_fp32"] = compare(rows, aligned, probs)
        checks["native_bf16"] = compare(rows, ref, release)
    if adapter.temperature != 1:
        checks["archive_scaled"] = compare(
            rows,
            probabilities(rows, archive, adapter.temperature),
            probabilities(rows, logits, adapter.temperature),
        )
    problems = {
        k: v for k, d in {**checks, "reference_repeat": rep}.items() if (v := violations(d, bounds))
    }
    if z_repeat != z_repeat2:
        problems["repeat"] = ["same_batch_logits_changed"]
    report.update(adapter_logits=logits, checks=checks, failures=problems, passed=not problems)
    if problems:
        raise RuntimeError(f"parity failed for {cfg['name']}: {problems}")


def check_adapter(adapter, cfg, out_dir):
    """Compare the stored and native outputs and retain the local diagnostic."""
    import torch
    import transformers

    target = Path(out_dir) / "parity.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    report = {
        "passed": False,
        "name": cfg["name"],
        "revision": cfg["revision"],
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "reference_path": {
            "kev": "independent PyTorch pointer, same merged backbone",
            "letters": "HF full vocabulary, same backbone",
            "clef": "vendor ClefModel, full output embeddings",
            "glide": "vendor decide_batch, shared patched kernel",
        }[cfg["family"]],
    }
    try:
        pack = read_pack(cfg)
        with torch.inference_mode():
            evaluate(adapter, cfg, pack, report)
        return report
    except Exception as exc:
        report.update(passed=False, error=type(exc).__name__)
        raise
    finally:
        report["seconds"] = time.monotonic() - t0
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, allow_nan=False) + "\n")
        tmp.replace(target)
        print(
            f"adapter parity {cfg['name']}: {report['passed']} in {report['seconds']:.1f}s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=LARGE)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/logits/_checks")
    parser.add_argument("--cuda", action="store_true", help="load one model and run the live gate")
    a = parser.parse_args()
    if a.cuda and not a.model:
        parser.error("--cuda requires --model")
    for model in [a.model] if a.model else LARGE:
        cfg = yaml.safe_load((ROOT / f"configs/models/{model}.yaml").read_text())
        pack = read_pack(cfg)
        print(f"{model} validated {len(pack['rows'])} controls", flush=True)
        if a.cuda:
            import torch

            from cdm.models.torch_adapters import load_torch_adapter

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            check_adapter(load_torch_adapter(cfg), cfg, a.out_dir / model)


if __name__ == "__main__":
    main()
