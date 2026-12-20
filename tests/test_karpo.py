"""Small offline Karpo interface tests. No vendor package or GPU needed."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cdm.models.karpo import KarpoAdapter, payload
from cdm.models.request import DecisionRequest

ROW = DecisionRequest("private", "ask", "which?", ("z", "a", "m"), None)


def test_native_choice_hides_target_and_preserves_order():
    body = payload(ROW)
    assert set(body) == {"state", "questions"}
    assert body["state"] == ROW.state and list(body["questions"]) == ["q"]
    assert body["questions"]["q"] == dict(
        type="choice", instructions="which?", criteria={"a": None, "m": None, "z": None}
    )
    assert tuple(body["questions"]["q"]["criteria"]) == ROW.options
    with pytest.raises(ValueError):
        payload(replace(ROW, gold_idx=0))
    with pytest.raises(ValueError):
        payload(replace(ROW, options=("same", "same")))


def test_native_plan_and_score_reject_invalid_outputs():
    torch = pytest.importorskip("torch")
    part = SimpleNamespace(
        keys=("q",),
        counts=(3,),
        input_ids=torch.tensor([8, 5, 4, 0]),
        markers=torch.tensor([3]),
        length=4,
    )
    native = SimpleNamespace(plan=lambda body: [part])
    adapter = KarpoAdapter(native)
    enc = adapter.encode(ROW)
    assert enc.ids == [8, 5, 4, 0]
    z = torch.tensor([2.0, -3.0, 1.0])
    native.question_logits = lambda bodies, plans: [{"q": z}]
    np.testing.assert_array_equal(adapter.score([enc], [ROW], 8192)[0], z.numpy())
    assert native.token_budget == 8192
    for bad in (torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0, float("nan")]), z.half()):
        native.question_logits = lambda bodies, plans, val=bad: [{"q": val}]
        with pytest.raises(ValueError):
            adapter.score([enc], [ROW], 8192)
    part.markers = torch.tensor([0])
    with pytest.raises(ValueError):
        adapter.encode(ROW)
