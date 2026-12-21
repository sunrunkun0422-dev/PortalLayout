import json

import numpy as np
import pytest

from portallayout.evaluation.floor_relations import inner_reference, score
from portallayout.evaluation.floor_relation_report import export


def rect(x, y=0.0, w=1.0, h=1.0):
    return dict(xy=[[x, y], [x + w, y], [x + w, y + h], [x, y + h]])


def test_missing_clipping_and_own_room_only():
    gt = {"a": rect(0), "b": rect(1)}
    pred = {"a": rect(-3), "b": rect(1)}
    report = score(pred, gt)
    assert report["inner_n"] == 40 and report["inner_coverage"] == 1.0
    assert report["inner_m"] == 0.5 and report["inner_raw_m"] == 1.5
    assert report["rooms"]["a"]["inner_raw_m"] == 3.0
    one = score({"b": rect(1)}, gt)
    assert one["inner_raw_m"] == 0 and one["inner_coverage"] == 0.5
    assert one["inner_m"] == 0.5 and one["rooms"]["a"]["iou2d"] is None
    assert one["iou2d"] == 0.5 and one["room_iou"] == 1.0
    assert one["missing"] == 1 and one["failed"] == 0
    bad = score({"b": {"status": "invalid_geometry"}}, gt)
    assert bad["failed"] == bad["missing"] == 1 and bad["iou2d"] is None
    assert bad["inner_m"] == 1 and bad["inner_raw_m"] is None
    json.dumps(bad, allow_nan=False)


@pytest.mark.parametrize("gap,ok", [(-0.051, False), (-0.05, True), (0.4, True), (0.401, False)])
def test_gap_orientation_and_span(gap, ok):
    gt = {"a": rect(0), "b": rect(1 + gap)}
    gt["a"]["xy"].reverse()
    ref = inner_reference(gt)
    assert bool(ref) is ok
    if ok:
        assert set(ref) == {"a", "b"}
        assert np.allclose(ref["a"][:, 0], 1.0)
        assert np.allclose(ref["b"][:, 0], 1.0 + gap)
    assert not inner_reference(gt, {"b"})
    assert not inner_reference({"a": rect(0), "b": rect(1.2, 0.71)})
    assert not inner_reference({"a": rect(0), "b": dict(xy=[[1.1, 0], [2, 0], [2, 1], [1.35, 1]])})


def test_ambiguity_and_blocker_can_be_excluded_from_eligible_set():
    gt = {"a": rect(0), "b": rect(1.3), "c": rect(1.1, w=0.08)}
    assert not inner_reference(gt, {"a", "b"})
    gt["c"] = rect(1.12, 0.35, 0.08, 0.2)
    assert all(len(v) == 16 for v in inner_reference(gt, {"a", "b"}).values())
    assert score({"a": rect(0), "b": rect(0.8)}, gt)["overlap_m2"] == pytest.approx(0.2)


def case(group, seed, draw, arm, distance, dataset="zind"):
    gt = {"a": rect(0), "b": rect(1.0)}
    pred = {"a": rect(0, w=1.0 + distance), "b": rect(1.0)}
    return dict(
        dataset=dataset,
        group=group,
        draw=draw,
        seed=seed,
        arm=arm,
        metrics=score(pred, gt),
        truth=gt,
        predictions=pred,
        edges=[dict(a=[0.0, 0.0], b=[1.0, 0.0], kind="W", prob=0.9)],
    )


def test_paired_report_separates_budgets_averages_seeds_and_clusters(tmp_path):
    records = [
        case(g, seed, draw, arm, dx)
        for g in ("01/a", "01/b", "02/a")
        for draw in (0, 1, 2)
        for seed in (123, 3407, 2026)
        for arm, dx in (("M2", 0.2), ("C5", 0.1), ("C7", 0))
    ]
    records.extend(
        case("area_1", 123, 0, arm, dx, "stanford") for arm, dx in (("C5", 0.1), ("M2", 0.2))
    )
    rows = export(records, tmp_path, [("C5", "M2"), ("C7", "C5")])
    r = next(r for r in rows if r["metric"] == "inner_m" and r["budget"] == "all")
    assert r["n"] == r["valid"] == 3 and r["clusters"] == 2
    assert r["delta"] == pytest.approx(-0.035) and r["p_holm"] == pytest.approx(2 / 10001)
    assert r["passed"]
    assert all(r["p_holm"] is None for r in rows if r["budget"] == "two")
    stan = next(r for r in rows if r["dataset"] == "stanford")
    assert stan["unit"] == "room" and stan["n"] == 2 and stan["low"] is None
    assert len(list((tmp_path / "cases").glob("*.js"))) == 7
    assert "showCase" in (tmp_path / "index.html").read_text()
    assert json.loads((tmp_path / "summary.json").read_text())["bootstrap"] == 10000


def test_unpaired_seed_blocks_claim(tmp_path):
    records = [
        case(g, seed, 0, arm, dx)
        for g in ("01/a", "02/a", "03/a")
        for seed in (123, 3407)
        for arm, dx in (("M2", 0.2), ("C5", 0.1))
    ]
    r = export(records[:-1], tmp_path, [("C5", "M2")])[0]
    assert r["incomplete"] == 1 and r["valid"] == 2
    assert not r["passed"]


def test_poly_checkpoint_resume_order_and_corruption(tmp_path, monkeypatch):
    import torch
    from portallayout.engine import relation_poly as poly
    from portallayout.evaluation import benchmark_cases as bc

    case = bc.make_case("zind", "0001/floor_01", {"m": [1, 2], "s": [3]}, 0)
    empty = bc.make_case("zind", "0002/floor_02", {"s": [1]}, 0)
    path = tmp_path / "inputs.jsonl"
    path.write_text(json.dumps(case) + "\n")
    contract = dict(role="fresh", source="frozen")
    seen = []

    def fake(row, cache):
        seen.append(row["group"])
        return {r: dict(status="ok", **rect(0)) for r in poly._multi(row)}, None

    monkeypatch.setattr(poly, "_predict", fake)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    poly._process(tmp_path, "fresh", path, contract)
    assert set(poly.load(tmp_path, "fresh", case)) == {"m"}
    path.write_text(json.dumps(case) + "\n" + json.dumps(empty) + "\n")
    poly._process(tmp_path, "fresh", path, contract)
    assert seen == [case["group"], empty["group"]]
    assert poly.load(tmp_path, "fresh", empty) == {}
    with pytest.raises(ValueError, match="contract"):
        poly._process(tmp_path, "fresh", path, dict(contract, source="other"))
    with pytest.raises(ValueError, match="checkpoint"):
        poly.load(tmp_path, "fresh", dict(case, rooms={"m": [2, 1]}))
    save = poly._path(tmp_path / "poly/fresh", case)
    result = bc.read(save)
    result["predictions"]["m"]["status"] = "changed"
    bc.save(save, result)
    with pytest.raises(ValueError, match="checkpoint"):
        poly.load(tmp_path, "fresh", case)


def test_report_gate_and_shared_ring_table(tmp_path):
    records = [
        dict(case(g, 123, 0, arm, dx), eligible=(arm != "C5"), portal_gate=False)
        for g in ("01/a", "02/a", "03/a")
        for arm, dx in (("M2", 0.2), ("C5", 0.1), ("C7", 0))
    ]
    pairs = export(records, tmp_path, [("C5", "M2"), ("C7", "C5")])
    arms = {r["treatment"]: r for r in pairs if r["metric"] == "inner_m"}
    assert arms["C7"]["passed"] is False and "portal_calibration" in arms["C7"]["blocked_by"]
    assert arms["C5"]["passed"] is False and "selection" in arms["C5"]["blocked_by"]
    js = (tmp_path / "cases/00000.js").read_text()
    payload = json.loads(js.split(",", 1)[1][:-2])
    assert len(payload["shapes"]) == 4
    values = [r["xy"]["b"] for r in payload["runs"]["0/123"].values()]
    assert set(values) == {payload["gt"]["b"]}
