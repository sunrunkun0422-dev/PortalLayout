import json

from . import run
from .observe import save


def test_partial_or_missing_records_cannot_complete_a_split(tmp_path):
    a = dict(uid="one", mode="all_arms", metrics={"A":{"iou2d":0.8}}, proposal={})
    b = dict(a, uid="two")
    assert not run.complete_coverage(tmp_path,"val",[a],True)["complete"]
    save(tmp_path/"coverage"/"val-frozen.json",
         dict(complete_split=True, selection=dict(protocol="natural",gate_only=False),
              rooms=[dict(uid=k,status="included") for k in ("one","two")]))
    assert not run.complete_coverage(tmp_path,"val",[a],True)["complete"]
    assert run.complete_coverage(tmp_path,"val",[a,b],True)["complete"]
    assert not run.complete_coverage(tmp_path,"val",[a,dict(b,errors={"frontend":"invalid"})],True)["complete"]
    # A proposed but unscored split cannot supply a valid gain training target.
    assert not run.complete_coverage(tmp_path,"val",[a,dict(b,proposal={"groups":[[0,1],[2,3]]})],False)["complete"]


def test_deployed_geojson_and_report_keep_fallback_and_missing(tmp_path):
    coords = [[0.,0.],[2.,0.],[2.,2.],[0.,2.]]
    metrics = dict(iou2d=.8, iou3d=None, wall_recall=.75,worst_region_coverage=.9, score_status="ok")
    base = dict(uid="house/floor/room", house="house", split="test", protocol="natural",
                contract="unit", ordinary=True, mode="all_arms", subgroup={"simple":True},
                view_ids=["a","b","c","d"], gate_reason="no_multiview_opening", proposal={"groups":None},
                oracle_available=False, solutions={"A":dict(status="ok",polygons=[coords])},
                metrics={"A":metrics,"C_raw":metrics})
    save(tmp_path/"natural/test/house/floor/room.json",base)
    bad = dict(base,uid="house/floor/other",failure="I/O",gate_reason="inference_failed", metrics={},solutions={})
    save(tmp_path/"natural/test/house/floor/other.json",bad)
    summary = run.report(tmp_path,"test","natural",None)
    assert not summary["formal_gate"]["passed"]
    assert summary["strata"]["all"]["paired"]["C"]["iou2d"]["n"] == 1
    features = json.loads((tmp_path/"reports/natural/test/selected.geojson").read_text())["features"]
    assert next(f for f in features if f["id"].endswith("other"))["geometry"] is None
    chosen = next(f for f in features if f["id"].endswith("/room"))
    assert chosen["geometry"]["type"] == "Polygon" and chosen["properties"]["arm"] == "A"
