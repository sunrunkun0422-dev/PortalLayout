"""Score only exported meshes, after inference, in ZInD local metric coordinates."""
import csv
from itertools import combinations
import hashlib
import math
import numpy as np
from shapely.geometry import Polygon, Point, mapping, shape
from shapely.ops import unary_union

from portallayout.evaluation.polylayout_floor import (
    ROOT, ARCHIVE, OLD, OUT, HOUSE, FLOOR, DATA, backend, read, save)
from experiments.polylayout_0528_floor01.verify import mesh_iou, solid, planar_iou

LABELS = {"prior_single":"原机位 18 图 · 逐房", "prior_joint":"原机位 18 图 · 联合",
          "draw_single":"随机抽取 18 图 · 逐房", "draw_joint":"随机抽取 18 图 · 联合",
          "all_single":"全量 55 图 · 逐房适配", "ragged_all":"全量 55 图 · 联合适配",
          "ragged_prior":"原机位 18 图 · 联合适配复核"}
BUNDLE = ROOT / "deliverables/polylayout_0528_all55"
GARAGE = "complete_room_07"
SOURCE = ARCHIVE / HOUSE / FLOOR


def footprint(mesh):
    v = np.array(mesh["verts"])
    low = min([v[::2], v[1::2]], key=lambda ring: ring[:,2].mean())
    polygon = Polygon(low[:,:2] * [-1.,1.])
    assert polygon.is_valid and polygon.area > 0
    return polygon


def annotations(inv):
    source = read(DATA / HOUSE / "zind_data.json")
    scale = source["scale_meters_per_coordinate"][FLOOR]
    refs = read(SOURCE / "reference.json")
    truth = {room: Polygon(np.array(x["footprint"]) * [-1,1]) for room,x in refs.items()}
    assert set(truth) == set(inv["all55"])
    checks = []
    for room,parts in source["merger"][FLOOR].items():
        for part, panos in parts.items():
            for name,p in panos.items():
                t = p["floor_plan_transformation"]
                a = np.deg2rad(t["rotation"])
                mat = np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
                def metric(key):
                    pts = np.array(p[key]["vertices"])
                    return Polygon((pts @ mat * t["scale"] + t["translation"]) * scale)
                center = inv["poses_zind_m"][name[5:]]["center"]
                assert truth[room].covers(Point(center))
                checks.append(planar_iou(metric("layout_complete"),truth[room]))
                if room == GARAGE and part == "partial_room_09" and p["is_primary"]:
                    wing = metric("layout_raw")
    assert len(checks) == 55 and min(checks) > .999999
    return refs, truth, wing, min(checks)


def new_records(mode, selection):
    files = sorted((OUT / "predictions").glob(mode + "*.json"))
    rows, calls, inputs = {}, [], {}
    for path in files:
        item = read(path)
        assert item["contract_sha256"] == backend._digest(OUT/"contract.json")
        assert item["views_sha256"] == backend._digest(OUT/"views.json")
        assert item["call"]["mode"] == mode and item["call"]["seed"] == 74
        assert not set(rows).intersection(item["predictions"])
        assert item["call"]["views"] == {r:4*len(ids) for r,ids in item["panos"].items()}
        inputs.update(item["panos"])
        rows.update(item["predictions"])
        calls.append(item["call"])
    assert inputs == selection and set(rows) == set(selection), (mode, list(rows))
    assert all(x["status"] == "ok" for x in rows.values())
    return rows, calls


def check_replay():
    inv = read(OUT/"inventory.json")
    provenance = read(SOURCE/"view_provenance.json")["perspective_rgb"]
    views = read(OUT/"views.json")
    with np.load(SOURCE / "persp/rgb/line_segments.npz") as lines:
        for room,ids in inv["prior18"].items():
            for j,i in enumerate(ids):
                for yaw in inv["yaw_degrees"]:
                    name = f"{room}_camera_{j}_frame_{yaw}_domain_rgb.jpg"
                    record = views[f"v{i}_{yaw}_rgb.jpg"]
                    assert record["sha256"] == provenance[name]
                    assert record["line_sha256"] == hashlib.sha256(lines[name].tobytes()).hexdigest()
                    assert record["calibration"] == read(SOURCE/"persp/pose"/name.replace("rgb.jpg","pose.json"))
    now = new_records("ragged_prior",inv["prior18"])[0]
    orig = read(OLD / "prediction.json")["joint"]
    pairs = {r:(orig[r]["mesh"],p["mesh"]) for r,p in now.items()}
    report = {}
    for r,(a,b) in pairs.items():
        va,vb = np.array(a["verts"]),np.array(b["verts"])
        report[r] = dict(footprint_iou=planar_iou(footprint(a),footprint(b)),
                         faces_equal=a["faces"]==b["faces"],
                         max_vertex_delta_m=float(abs(va-vb).max()) if va.shape==vb.shape else None)
    save(OUT/"replay_check.json", report)
    print("Matched inputs, old vs ragged outputs",report)
    return report


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(pred,truth,refs,wing,rows):
    assert set(pred) == set(truth)
    gt, estimated = (unary_union(list(x.values())) for x in (truth,pred))
    missed, extra = gt.difference(estimated).area, estimated.difference(gt).area
    repeated = sum(p.area for p in pred.values())-estimated.area
    assert math.isclose(estimated.area,gt.area-missed+extra,abs_tol=1e-7)
    per_room = {}
    for r,a in truth.items():
        b = pred[r]
        i3d = mesh_iou(solid(refs[r]["mesh"]),solid(rows[r]["mesh"])) if "mesh" in refs[r] else None
        per_room[r] = dict(iou=planar_iou(a,b), iou3d=i3d, gt_m2=a.area,predicted_m2=b.area,
                           missed_m2=a.difference(b).area,extra_m2=b.difference(a).area,
                           gt_edges=len(a.exterior.coords)-1,predicted_edges=len(b.exterior.coords)-1)
    solid_scores = [x["iou3d"] for x in per_room.values() if x["iou3d"] is not None]
    assert len(solid_scores)==7
    pairs = sorted([dict(a=a,b=b,m2=pred[a].intersection(pred[b]).area)
                    for a,b in combinations(sorted(pred),2)],key=lambda p:-p["m2"])
    return dict(floor_iou=planar_iou(gt,estimated), mean_room_iou=float(np.mean([x["iou"] for x in per_room.values()])),
                scored_rooms=len(per_room), missed_m2=missed, extra_m2=extra, repeated_m2=repeated,
                gt_m2=gt.area,predicted_m2=estimated.area,intersection_m2=estimated.intersection(gt).area,
                mean_room_iou3d=float(np.mean(solid_scores)),scored_rooms_3d=len(solid_scores),
                wing_recall=pred[GARAGE].intersection(wing).area/wing.area,
                rooms=per_room,overlaps=[x for x in pairs if x["m2"]>1e-8])


def export_geo(name, polygons, ids):
    path = BUNDLE / "geometry" / (name + ".geojson")
    features = [dict(type="Feature",id=r,properties=dict(room_id=r,pano_ids=ids[r]),
                     geometry=mapping(poly)) for r,poly in polygons.items()]
    save(path,dict(type="FeatureCollection",name=name,coordinate_frame="ZInD 0528 floor_01 XY local metres",
                   features=features))
    for feature in read(path)["features"]:
        assert shape(feature["geometry"]).equals(polygons[feature["id"]])


def score():
    inv = read(OUT/"inventory.json")
    refs, truth, wing, check = annotations(inv)
    old = read(OLD/"prediction.json")
    previous = read(ROOT / "deliverables/layout_case_0528/all.json")["selected"]
    assert previous == {r[-2:]:["pano_"+str(i) for i in ids] for r,ids in inv["all55"].items()}
    summary = dict(house=HOUSE,floor=FLOOR, registered_panos=55, gt_check_min_iou=check,
                   gt_sha256=backend._digest(SOURCE/"reference.json"),
                   old_prediction_sha256=backend._digest(OLD/"prediction.json"),
                   cases={}, alternative_18_check=check_replay())
    export_geo("gt",truth,inv["all55"])
    export_geo("wing_raw",{"partial_room_09":wing},{"partial_room_09":[92,94,95,96,97]})
    floor_csv, room_csv = [], []
    for mode,label in LABELS.items():
        which = "prior18" if mode.startswith("prior") or mode=="ragged_prior" else ("draw18" if mode.startswith("draw") else "all55")
        selection = inv[which]
        if mode.startswith("prior"):
            source = "independent" if mode.endswith("single") else "joint"
            rows, calls = old[source], []
        else:
            rows, calls = new_records(mode, selection)
        polygons = {r:footprint(rows[r]["mesh"]) for r in sorted(truth)}
        export_geo(mode,polygons,selection)
        result = evaluate(polygons,truth,refs,wing,rows)
        if mode.startswith("prior"):
            verified = read(OLD/"summary.json")["metrics"][source]
            assert abs(verified["floor_union_iou"]-result["floor_iou"])<1e-10
            assert abs(verified["room_mean_footprint_iou"]-result["mean_room_iou"])<1e-10
        panos = sum(map(len,selection.values()))
        tier = ("本地适配诊断" if mode in ("all_single","ragged_all","ragged_prior")
                else ("历史原版前向" if mode.startswith("prior") else "本次原版前向"))
        summary["cases"][mode] = dict(**result, selection=selection, label=label,panos=panos, calls=calls,tier=tier)
        floor_csv.append({"实验":label,"模式":mode,"来源":tier,"候选全景":55,"输入全景":panos,"输入透视图":panos*4,
                          "有效房间":len(polygons),"整层IoU":result["floor_iou"],"逐房平均IoU":result["mean_room_iou"],
                          "漏估m²":result["missed_m2"],"多估m²":result["extra_m2"],"重复占地m²":result["repeated_m2"],
                          "GT并集m²":result["gt_m2"],"预测并集m²":result["predicted_m2"],"交集m²":result["intersection_m2"],
                          "车库左翼覆盖率":result["wing_recall"],"3D有效房间":len([1 for v in refs.values() if "mesh" in v]),
                          "逐房平均3D_IoU":result["mean_room_iou3d"]})
        for room,item in result["rooms"].items():
            room_csv.append({"实验":label,"模式":mode,"来源":tier,"完整房间":room,"全景数":len(selection[room]),
                             "机位ID":" ".join(map(str,selection[room])),"平面IoU":item["iou"],
                             "GT面积m²":item["gt_m2"],"预测面积m²":item["predicted_m2"],
                             "漏估m²":item["missed_m2"],"多估m²":item["extra_m2"],
                             "GT边数":item["gt_edges"],"预测边数":item["predicted_edges"],
                             "3D_IoU":item["iou3d"] if item["iou3d"] is not None else "N/A"})
        print(label, floor_csv[-1])
    summary["solver_control"] = read(OUT/"solver_check.json")
    summary["block_comparisons"] = {k:{n:x for n,x in v.items() if n!="mesh"}
                                      for k,v in read(OUT/"blocked_check.json").items()}
    save(BUNDLE/"results.json",summary)
    write_csv(BUNDLE/"floor_metrics.csv",floor_csv)
    write_csv(BUNDLE/"room_metrics.csv",room_csv)
    write_csv(BUNDLE/"cameras.csv",[{"房间":r,"全部候选":" ".join(map(str,ids)),"全景数":len(ids),
              "本次随机抽取":" ".join(map(str,inv["draw18"][r])),"历史抽取":" ".join(map(str,inv["prior18"][r]))}
             for r,ids in inv["all55"].items()])
