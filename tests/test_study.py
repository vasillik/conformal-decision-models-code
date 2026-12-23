"""Offline checks for the study entry point and the Laya control design."""

from pathlib import Path

import pytest
from experiments.build_controls import lookup
from experiments.study import LAYA_ONLY, MODEL_NAMES, SIZES, commands, panels

ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_plan():
    tasks = [(m, t) for m in MODEL_NAMES for t in panels(m, "all")]
    assert len(set(tasks)) == len(tasks) == 32
    assert sum(SIZES[t] for m, t in tasks) == 849884
    for model in MODEL_NAMES:
        assert panels(model, "fewrel") == ("fewrel_v1",)
        assert panels(model, "intent") + panels(model, "fewrel") == panels(model, "all")
        assert bool(set(panels(model, "all")) & set(LAYA_ONLY)) == (model == "laya-421m")
        assert [args[-1] for args in commands("score", "all", model)] == list(panels(model, "all"))


@pytest.mark.parametrize("scope", ["intent", "fewrel", "all"])
def test_each_analysis_has_an_entry_point(scope):
    for action in ("prepare", "analyze"):
        for args in commands(action, scope):
            script = args[1].replace(".", "/") + ".py" if args[0] == "-m" else args[0]
            assert (ROOT / script).is_file()
            if action == "analyze":
                assert script not in ("main.py", "experiments/prepare_data.py")
    assert list(commands("analyze", scope))[-1][0] == "make_tables.py"


def test_list_only_keeps_unseen_misses_in_denominator():
    fit = [(["a", "b"], "a"), (["b", "a"], "b")]
    test = [(["b", "a"], "a"), (["a", "c"], "c"), (["a", "d"], "b")]
    result = lookup(fit, test)
    assert result == {"n": 3, "known": 1, "expected": 0.333333}


def test_repeated_builds_keep_the_catalog_input_digest(tmp_path):
    import gzip
    import json

    from experiments.build_lists import write_lists

    file = tmp_path / "panel.jsonl.gz"
    rows = [{"item_id": "a", "options": ["one", "two"]}]
    write_lists(file, rows)
    first = file.read_bytes()
    assert first[4:8] == bytes(4)
    other = tmp_path / "second.jsonl.gz"
    write_lists(other, rows)
    assert other.read_bytes() == first
    # A previous export may have stored a timestamp in the gzip header.
    previous = gzip.compress((json.dumps(rows[0]) + "\n").encode(), mtime=1000)
    file.write_bytes(previous)
    write_lists(file, rows)
    assert file.read_bytes() == previous
    with pytest.raises(ValueError, match="changed"):
        write_lists(file, [{"item_id": "b"}])
    assert file.read_bytes() == previous


def test_reference_digests_cover_the_declared_panels():
    from main import token_checks

    for model in MODEL_NAMES:
        for task in panels(model, "all"):
            reference = token_checks(model, task)
            if task in ("clinc150", "banking77", "full_v1"):
                assert reference is None
            else:
                size = 512 if task == "ablations_v1" else 1024
                assert len(reference) == (SIZES[task] + size - 1) // size
                assert all(len(bytes.fromhex(value)) == 32 for value in reference)
