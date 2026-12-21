import json

import pytest
import torch

from portallayout.evaluation import relation_selection as selection
from portallayout.models.floor_relations import constraints


def result(x, iou=0.0, missing=0.0, ok=True):
    return dict(inner_m=x, delta_iou=iou, delta_missing_m2=missing, coverage_ok=ok)


def test_floor_average_and_strict_guard():
    s = selection._summarize
    floors = {
        "a": [result(0.1), result(0.3)],
        "b": [result(0.4), result(0.4)],
        "c": [result(None), result(None)],
    }
    summary = s(0.08, floors)
    assert summary["inner_m"] == pytest.approx(0.3)
    assert summary["inner_n"] == 2 and summary["n"] == 3 and summary["eligible"]
    assert not s(0.08, {"a": [result(0.1, iou=-0.001)]})["eligible"]
    assert s(0.08, {"a": [result(0.1, missing=0.05)]})["eligible"]
    assert not s(0.08, {"a": [result(0.1, missing=0.051)]})["eligible"]
    assert not s(0.08, {"a": [result(0.1, ok=False)]})["eligible"]
    assert not s(0.08, {"a": [result(0.1), result(0.1, iou=None)]})["eligible"]
    assert not s(0.08, {"a": [result(None)]})["eligible"]


def test_fixed_matches_inference():
    g = dict(
        xy=torch.zeros(8, 2),
        wall_pair_features=torch.tensor([[0.3, 1.0], [0.9, 1.0]]),
        room_pair_features=torch.tensor([[0.3, 0.2]]),
        portal_pairs=torch.tensor([[0, 1]]),
        portal_pair_features=torch.tensor([[0.3, 0.2, 0.1]]),
        origins=torch.zeros(2, 2),
    )
    p = dict(
        reliability=torch.rand(8),
        thickness=torch.rand(2),
        share=torch.rand(1),
        wall_sigma=torch.rand(2),
    )
    expected = constraints(g, p, "fixed", 0.18)
    actual = selection._fixed(g, 0.18)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("feasible", [True, False])
def test_selected_or_infeasible_and_contract(tmp_path, monkeypatch, feasible):
    out = tmp_path / "lock.json"

    def contract(root, seeds, limit, device):
        return dict(cases=["floor"], seeds=seeds, limit=limit)

    calls = []

    def grid(*args):
        calls.append(True)
        return [
            selection._summarize(t, {"floor": [result(v, ok=feasible and t != 0.08)]})
            for t, v in zip((0.08, 0.12, 0.18), (0.01, 0.04, 0.03))
        ]

    monkeypatch.setattr(selection, "_contract", contract)
    monkeypatch.setattr(selection, "_grid", grid)
    r = selection.select(tmp_path, [123], out, limit=4)
    assert r == selection.select(tmp_path, [123], out, limit=4) and len(calls) == 1
    assert r["thickness"] == (0.18 if feasible else 0.12)
    assert r["feasible"] == feasible and r["smoke"]
    assert r["status"] == ("selected" if feasible else "infeasible")
    with pytest.raises(ValueError, match="contract"):
        selection.select(tmp_path, [123], out)
    r["thickness"] = 0.08
    out.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="contract"):
        selection.select(tmp_path, [123], out, limit=4)
