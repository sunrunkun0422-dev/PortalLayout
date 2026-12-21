"""CPU-only replay checks using known observation identities and synthetic rooms."""

import json

import pytest

from tools import score_relation_baselines as score


def _room(start, single=False):
    return dict(
        status="ok", single=single, xy=[[start, 0], [start + 1.0, 0], [start + 1.0, 1.0], [start, 1.0]]
    )


def _packet(draw=0, dataset="zind"):
    rooms = {"left": [1, 2], "right": [3, 4]}
    if not draw:
        rooms.update(single=[5], unobserved=[])
    case = dict(rooms=rooms, dataset=dataset, draw=draw, group="a/floor_01")
    preds = {}
    for seed in score.data.SEEDS:
        for arm, shift in (("A4", 0.2), ("A7", 0.1), ("hard", 0.0)):
            output = dict(left=_room(0.0), right=_room(1.2 + shift))
            if not draw:
                output["single"] = _room(3.0, True)
            preds[f"Z3_{seed}/{arm}"] = output
    return dict(case=case, predictions=preds)


def _contract(root, role):
    path = root / "observations" / role / "contract.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(role=role, seeds=score.data.SEEDS)))


def test_preview_missing_poly_no_view_and_single(tmp_path, monkeypatch):
    _contract(tmp_path, "selection")
    p = _packet()
    monkeypatch.setattr(score.io, "observations", lambda *a: [p])
    truth = {**p["predictions"]["Z3_123/hard"], "unobserved": _room(5.0)}
    monkeypatch.setattr(score.benchmark_geometry, "truth", lambda case: truth)
    out = tmp_path / "report"
    rows = score.run(tmp_path, ["selection"], out, 1)
    meta = json.loads((out / "baseline_protocol.json").read_text())
    assert meta["roles"]["selection"]["unavailable_poly"] == ["a/floor_01"]
    assert not any(r["control"] == "P0" for r in rows)
    result = next(
        r for r in rows if r["metric"] == "iou2d" and r["control"] == "M0" and r["treatment"] == "M2"
    )
    assert result["left"] == pytest.approx(0.75)
    assert result["seeds"] == 3 and result["n"] == 1 and result["valid"] == 1
    assert (out / "index.html").exists()
    assert not (out / "two_joint").exists()


def test_same_two_view_draws_and_frozen_comparator(tmp_path, monkeypatch):
    _contract(tmp_path, "strict")
    inputs = [_packet(i) for i in range(1, 6)]
    monkeypatch.setattr(score.io, "observations", lambda *a: inputs)
    monkeypatch.setattr(score.data.bc, "DEFAULT_ROOT", tmp_path)
    (tmp_path / "poly_contract.json").write_text("{}")
    truth = inputs[0]["predictions"]["Z3_123/hard"]
    monkeypatch.setattr(score.benchmark_geometry, "truth", lambda case: truth)
    stock = dict(left=_room(0.1), right=_room(1.3))
    seen = []

    def original(case):
        seen.append((case["draw"], case["rooms"]))
        yield "Poly", "stock", 0, stock, None
        yield "Poly", "joint", 0, truth, None

    monkeypatch.setattr(score.round2_benchmark, "_original", original)
    out = tmp_path / "strict"
    rows = score.run(tmp_path, ["strict"], out)
    table = next(
        r for r in rows if r["metric"] == "iou2d" and r["treatment"] == "M2" and r["control"] == "P0"
    )
    assert table["delta"] > 0 and table["n"] == 1 and table["draws"] == 5 and table["seeds"] == 3
    joint = json.loads((out / "two_joint" / "summary.json").read_text())["pairs"]
    compare = next(r for r in joint if r["metric"] == "iou2d" and r["control"] == "P0-joint")
    assert compare["delta"] == 0.0
    assert {i for i, room in seen} == set(range(1, 6))
    assert all(rooms == inputs[0]["case"]["rooms"] for _, rooms in seen)


def test_split_guard_and_changed_predictions_before_evaluation(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="separate"):
        score.run(tmp_path, ["selection", "test"], tmp_path)
    p = _packet()
    p["predictions"]["Z3_123/A4"]["single"] = _room(4.0, True)
    monkeypatch.setattr(score.benchmark_geometry, "truth", lambda case: pytest.fail("Premature labels"))
    with pytest.raises(ValueError, match="unshared"):
        list(score._packet_rows(p, tmp_path, "selection", score.data.SEEDS))
    bad = _packet(1)
    bad["case"]["rooms"]["right"].pop()
    with pytest.raises(ValueError, match="two-view"):
        list(score._packet_rows(bad, tmp_path, "strict", score.data.SEEDS))
