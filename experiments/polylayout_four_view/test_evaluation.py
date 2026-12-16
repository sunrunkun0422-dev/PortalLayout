import json
from pathlib import Path

import numpy as np
import pytest

from experiments.polylayout_four_view.dataset import GARAGE, GARAGE_VIEWS, MANIFEST, iter_cases
from experiments.polylayout_four_view.evaluation import aggregate, evaluate, evaluate_opening


def square(x=0):
    return [[x,0], [x+1,0], [x+1,1], [x,1]]


def test_partial_coverage_and_state():
    truth = dict(polygon=[[0,0],[2,0],[2,1],[0,1]], height_m=2,
                 subregions={"left": square(0), "right": square(1)})
    half = evaluate(dict(polygons=[square()], floor_m=0.5, ceiling_m=2.5), truth)
    assert half["iou2d"] == .5 and half["iou3d"] == pytest.approx(1.5/4.5)
    assert half["worst_region_coverage"] == 0 and half["walls_total"] == 4
    assert evaluate(None, truth)["iou2d"] is None
    assert evaluate(dict(status="backend_failed", polygons=[]), truth)["iou2d"] is None
    assert evaluate(dict(status="ok", polygons=[]), truth)["iou3d"] == 0
    assert evaluate(dict(polygons=[square()], height_m=1), dict(polygon=square()))["iou3d"] is None


def test_slab_union_and_holes():
    p = square()
    truth = dict(polygon=p, height_m=2)
    prediction = dict(parts=[dict(polygon=p, floor_m=0., ceiling_m=1.2),
                             dict(polygon=p, floor_m=.7, ceiling_m=2.)])
    identity = evaluate(prediction, truth)
    assert identity["iou3d"] == pytest.approx(1.) and identity["wall_recall"] == 1.
    outer = [[0,0],[3,0],[3,3],[0,3]]
    hole = [[1,1],[2,1],[2,2],[1,2]]
    with_holes = dict(polygon=outer, holes=[hole], height_m=2)
    assert evaluate(dict(polygon=outer, height_m=2), with_holes)["iou3d"] == pytest.approx(8/9)


def test_pairing_counts_and_cluster_ci():
    rows = [dict(uid=h, house=h, arm=a, iou2d=v, subgroup={"primary":True})
            for h, a, v in (("x","A",.4),("x","C",.5),("y","A",.8),("y","C",.9),
                           ("z","A",None),("z","C",.2))]
    data = aggregate(rows, bootstrap=100)["strata"]["primary"]
    score = data["paired"]["C"]["iou2d"]
    assert score["delta"] == pytest.approx(.1)
    assert score["ci95"] == pytest.approx([.1,.1]) and score["houses"] == 2
    assert data["arms"]["A"]["metrics"]["iou2d"]["n"] == 2
    assert data["arms"]["C"]["metrics"]["iou2d"]["n"] == 3


def test_opening_assignment_permutation_and_joint_match():
    t = dict(cut_status="proxy_positive", cut_candidates=[
        dict(segment=[[0,0],[1,0]],groups=[[0,1],[2,3]],two_per_side=True),
        dict(segment=[[4,0],[5,0]],groups=[[0,2],[1,3]],two_per_side=True)])
    good = evaluate_opening(dict(segment=[[1,0],[0,0]], groups=[[3,2],[1,0]]), t)
    mismatch = evaluate_opening(dict(segment=[[4,0],[5,0]],groups=[[3,2],[1,0]]), t)
    assert good["cut_and_group_hit"] and good["cut_endpoint_error_m"] == 0
    assert mismatch["opening_hit"] and mismatch["grouping_correct"] and not mismatch["cut_and_group_hit"]


@pytest.mark.skipif(not (MANIFEST/"room_index.jsonl").exists(), reason="local ZInD Phase 0 archive required")
def test_garage_mesh_iou_and_coordinate_contract():
    past = Path(__file__).resolve().parents[1] / "polylayout_0528_split07"
    ledger = []
    case = next(iter_cases("test",uids=[GARAGE],overrides={GARAGE:GARAGE_VIEWS},ledger=ledger))
    assert case["subgroup"]["primary"] and not case["subgroup"]["primary_unseen"]
    assert ledger[0]["selection"] == "explicit_regression" and case["subgroup"]["eligible_opening"]
    assert case["truth"]["camera_regions"] == ["partial_room_09"]*2 + ["partial_room_11"]*2
    stations = json.loads((past/"selection.json").read_text())["rooms"]
    for v, old in zip(case["views"], stations["partial_room_09"] + stations["partial_room_11"]):
        assert v["center"] == pytest.approx([-old["center"][0], old["center"][1]])
        assert v["camera_height_m"] == pytest.approx(old["center"][2])
    previous = json.loads((past/"prediction.json").read_text())
    metrics = json.loads((past/"result.json").read_text())["metrics"]
    for arm, prior in [("whole","four_whole"),("split","four_split_union")]:
        parts = []
        for row in previous[arm].values():
            mesh = row["mesh"]
            verts = np.array(mesh["verts"])*[-1,1,1]
            low = min([verts[::2],verts[1::2]],key=lambda v: v[:,2].mean())
            parts.append(dict(polygon=low[:,:2].tolist(),mesh=dict(verts=verts.tolist(),
                              faces=np.array(mesh["faces"])[:,::-1].tolist())))
        result = evaluate(dict(parts=parts),case["truth"])
        assert result["iou2d"] == pytest.approx(metrics[prior]["iou_2d"], abs=2e-6)
        assert result["iou3d"] == pytest.approx(metrics[prior]["iou_3d"], abs=2e-6)
