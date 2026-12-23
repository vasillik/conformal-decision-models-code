"""Small independent probes of the parity checks, without downloads or model weights."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import softmax

from cdm.infer.parity import (
    CELLS,
    ROOT,
    compare,
    limits,
    probabilities,
    sample,
    signature,
    validate_pack,
    violations,
)
from cdm.models.kev import EncodedRow
from cdm.models.request import DecisionRequest

CHECKS = runpy.run_path(str(ROOT / "experiments/adapter_parity.py"))


def controls():
    return [
        dict(
            base_id=str(i),
            item_id=f"{i}|K{k}|{comp}",
            K=k,
            state="request",
            instruction="choose",
            options=[str(t) for t in range(k)],
            dataset="clinc150",
            n_tokens=8 + i,
            composition=comp,
            gold_idx=0,
            logits=[1.0] + [0.0] * (k - 1),
            split="cal" if i < 40 else "test",
        )
        for i in range(160)
        for k, comp in CELLS
    ]


def test_controls_are_frozen_by_request_and_thresholds():
    panel = sample(controls())
    assert len(panel) == 96 and len({r["base_id"] for r in panel}) == 96
    assert [r["item_id"] for r in panel] == [r["item_id"] for r in sample(controls()[::-1])]
    more = [
        dict(r, item_id="b" + r["item_id"], base_id="b" + r["base_id"], dataset="banking77")
        for r in panel
    ]
    cfg = {"name": "kev-27b"}
    pack = {"config": cfg, "rows": panel + more}
    validate_pack(pack, cfg)
    with pytest.raises(ValueError, match="revision"):
        validate_pack(pack, dict(cfg, revision="new"))
    pack["rows"][0] = pack["rows"][1]
    with pytest.raises(ValueError, match="repeated request"):
        validate_pack(pack, cfg)


def test_wrong_answer_and_distribution_are_caught():
    row = sample(controls())[0]
    p = np.eye(row["K"])[0]
    good = compare([row], [p], [p])
    bounds = limits(good)
    assert not violations(good, bounds)
    wrong = compare([row], [p], [np.roll(p, 1)])
    assert wrong["lac"]["coverage_changed"] == 1
    assert wrong["argmax_changes"] == 1
    assert "max_rank_margin" in violations(wrong, bounds)
    with pytest.raises(ValueError, match="invalid logits"):
        probabilities([row], [[np.nan] * row["K"]])
    with pytest.raises(ValueError, match="invalid probabilities"):
        compare([row], [p], [p * 0.98])


def test_live_entrypoint_writes_pass_and_failure(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    rows = sample(controls())
    e = EncodedRow(ids=[1, 2], decide=1, opts=[])
    for r in rows:
        r.update(n_tokens=2, token_signature=signature(e))
    pack = {"rows": rows, "temperature": 1.0, "archive_sha256": {}}
    cfg = {"name": "glide-0.8b", "revision": "mock", "family": "glide"}

    def decide_batch(items):
        result = []
        for item in items:
            names = item["questions"]["q"]["criteria"]
            p = softmax([1.0] + [0.0] * (len(names) - 1))
            result.append(
                {
                    "usage": {"input_tokens": 2},
                    "answers": {"q": {"probabilities": dict(zip(names, p, strict=True))}},
                }
            )
        return result

    adapter = SimpleNamespace(
        family="glide",
        temperature=1.0,
        model=SimpleNamespace(decide_batch=decide_batch),
        encode=lambda q: e,
        score=lambda es, qs, budget: [[1.0] + [0.0] * (len(q.options) - 1) for q in qs],
    )
    check = CHECKS["check_adapter"]
    monkeypatch.setitem(check.__globals__, "read_pack", lambda cfg: pack)
    assert check(adapter, cfg, tmp_path)["passed"]
    assert json.loads((tmp_path / "parity.json").read_text())["n"] == 96
    rows[0]["logits"].reverse()
    with pytest.raises(RuntimeError, match="archive"):
        check(adapter, cfg, tmp_path)
    assert not json.loads((tmp_path / "parity.json").read_text())["passed"]
    rows[0]["token_signature"] = "mismatch"
    with pytest.raises(ValueError, match="input mismatch"):
        check(adapter, cfg, tmp_path)
    assert not json.loads((tmp_path / "parity.json").read_text())["passed"]


def test_full_vocabulary_and_pointer_on_padded_batch(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("huggingface_hub")
    qs = [DecisionRequest("x", "a", "b", ("first", "second"), None)] * 2
    encs = [EncodedRow(ids, len(ids) - 1, [0, 1]) for ids in ([1, 2], [4, 2, 5])]

    def forward(input_ids, attention_mask, use_cache):
        assert attention_mask.tolist() == [[1, 1, 0], [1, 1, 1]]
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

    tok = SimpleNamespace(convert_tokens_to_ids=lambda token: ord(token) - 65)
    a = SimpleNamespace(
        family="letters",
        tok=tok,
        backbone=SimpleNamespace(model=forward, device="cpu", pad=0),
        source_model=SimpleNamespace(get_output_embeddings=lambda: lambda h: h * torch.arange(24)),
    )
    fn = CHECKS["native_causal"]
    logits, extra = fn(a, qs, encs, {})
    assert logits == [[0, 2], [0, 5]]
    assert max(extra["allowed_mass"]) < 0.01
    a.family = "kev"
    a.temperature = 1.0
    torch.save(
        {
            "head": {
                **{k + ".weight": torch.ones(1, 1) for k in ("q", "k")},
                **{k + ".bias": torch.zeros(1) for k in ("q", "k")},
            }
        },
        tmp_path / "head.pt",
    )
    logits, _ = fn(a, qs, encs, {"local_checkpoint": str(tmp_path)})
    assert logits == [[2, 4], [20, 10]]


@pytest.fixture
def clef_module():
    import yaml

    pytest.importorskip("torch")
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import LocalEntryNotFoundError

    from cdm.models.clef import load_vendor_module

    spec = yaml.safe_load((ROOT / "configs/models/clef.yaml").read_text())
    try:
        source = hub.hf_hub_download(
            spec["hub_id"],
            "joint_schema_model.py",
            revision=spec["revision"],
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        pytest.skip("Requires the pinned Clef source in the Hugging Face cache")
    return load_vendor_module(Path(source))


@pytest.mark.data
def test_clef_reference_uses_original_order(clef_module):
    torch = pytest.importorskip("torch")
    m = clef_module

    def tok(text, **kwargs):
        return SimpleNamespace(input_ids=[1] * max(1, len(text) // 4))

    q = DecisionRequest("x", "the prompt", "choose", ("z", "a", "c"), None)
    r = m.encode_record(tok, CHECKS["record"](q))
    ids = list(r.input_ids)
    enc = EncodedRow(ids, len(ids) - 1, [])
    emb = torch.nn.Embedding(3, 8)

    class Backbone(torch.nn.Module):
        def get_output_embeddings(self):
            return emb

        def model(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=emb(input_ids))

    class Head(torch.nn.Module):
        def forward(self, *args):
            return [[torch.tensor([1.0, 2.0, 3.0])]]

    a = SimpleNamespace(
        head=SimpleNamespace(m=m, tok=tok, head=Head()),
        backbone=SimpleNamespace(device="cpu", pad=0),
        source_model=Backbone(),
    )
    logits, _ = CHECKS["native_clef"](a, [q], [enc])
    assert logits == [[3.0, 1.0, 2.0]]


def test_numerical_ties_are_reported_but_preserve_top_set():
    rows = sample(controls())[:3]
    scores = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    near = scores + [-1e-10, 1e-10, 0.0, 0.0, 0.0]
    info = compare(rows, [scores] * 3, [near] * 3)
    assert info["roundoff_ties"] == info["argmax_changes"] == 3
    assert "argmax_changes" not in violations(info, limits(info))
    bad = compare(rows, [scores] * 3, [[0.25, 0.75, 0.0, 0.0, 0.0]] * 3)
    assert bad["roundoff_ties"] == 0 and "argmax_changes" in violations(bad, limits(info))


@pytest.mark.data
def test_clef_reference_checks_each_precision_and_option_order(clef_module):
    torch = pytest.importorskip("torch")
    from cdm.models.torch_adapters import ClefTorchAdapter

    module = clef_module

    def tok(text, **kwargs):
        return SimpleNamespace(input_ids=[1] * max(1, len(text) // 4))

    q = DecisionRequest("x", "text", "choose", ("z", "a", "c"), None)
    r = module.encode_record(tok, CHECKS["record"](q))
    ids = list(r.input_ids)
    enc = EncodedRow(ids, len(ids) - 1, [])
    emb = torch.nn.Embedding(3, 8).bfloat16()

    class Backbone(torch.nn.Module):
        def get_output_embeddings(self):
            return emb

        def model(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=emb(input_ids))

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("values", torch.tensor([1.0199, 2.0677, 3.0158]))

        def forward(self, states, input_ids, mask, records, table):
            assert states.dtype == table.dtype == self.values.dtype
            return [[self.values] for _ in records]

    a = ClefTorchAdapter.__new__(ClefTorchAdapter)
    a.head = SimpleNamespace(m=module, tok=tok, head=Head())
    a.backbone = SimpleNamespace(device="cpu", pad=0)
    a.source_model = Backbone()
    a.encoded = {"x": r}
    a.embedding_weight = emb.weight
    a.enable_precision_check()
    with torch.inference_mode():
        z, extra = CHECKS["native_clef"](a, [q], [enc])
        release = a.release_readout(q, emb(torch.tensor(ids)))
    np.testing.assert_array_equal(release, z[0])
    assert z[0] != extra["fp32_logits"][0]
    np.testing.assert_allclose(extra["fp32_logits"][0], [3.0158, 1.0199, 2.0677])
