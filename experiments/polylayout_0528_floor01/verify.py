"""Verify a fresh 0528/floor_01 replay against the frozen official-view ZInD run."""
import csv
import hashlib
import io
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BASE = HERE.parent/"polylayout_zind_floor_axes/run/test"
HOUSE, FLOOR = "0528", "floor_01"
MODES = ("independent", "joint")
ROOM_FIELDS = ("footprint_iou", "iou3d", "chamfer_m", "walls_hit", "walls", "room_hit")
PIXEL_FIELDS = ("depth_m", "normal_10")
sys.path.insert(0, str(HERE.parent/"polylayout_gap_diagnosis/vendor/site"))
import manifold3d


def read(path):
    return json.loads(path.read_bytes())


def write(path, content):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content)
    os.replace(tmp, path)


def planar_iou(a, b):
    return a.intersection(b).area / a.union(b).area


def solid(mesh):
    obj = manifold3d.Manifold(manifold3d.Mesh(np.asarray(mesh["verts"], np.float32),
                                              np.asarray(mesh["faces"], np.uint32)))
    if obj.status() != manifold3d.Error.NoError or obj.volume() <= 0:
        raise ValueError("Invalid input mesh")
    return obj


def mesh_iou(a, b):
    intersection = a ^ b
    if intersection.status() != manifold3d.Error.NoError:
        raise ValueError("Mesh intersection failed")
    v = intersection.volume()
    return v / (a.volume() + b.volume() - v)


def coordinates(refs, floor):
    annotation = read(PROJECT/"data/ZInD"/HOUSE/"zind_data.json")
    scale = annotation["scale_meters_per_coordinate"][FLOOR]
    original = annotation["merger"][FLOOR]
    assert set(original) == set(floor["rooms"]) == set(refs)
    gt_alignment, camera_errors = [], []
    for rid, reference in refs.items():
        # The saved evaluation footprint has world X mirrored relative to ZInD's floor drawing.
        world = Polygon(np.asarray(reference["footprint"]) * [-1., 1.])
        panos = {p["image_path"]: p for part in original[rid].values() for p in part.values()}
        for p in panos.values():
            if not p.get("layout_complete", {}).get("vertices"):
                continue
            t = p["floor_plan_transformation"]
            a = np.deg2rad(t["rotation"])
            rotation = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            xy = (np.asarray(p["layout_complete"]["vertices"])@rotation * t["scale"] + t["translation"]) * scale
            poly = Polygon(xy)
            if poly.is_valid and poly.area > 0:
                gt_alignment.append(planar_iou(world, poly))
        for station in floor["rooms"][rid]:
            p = panos[station["image"]]
            t = p["floor_plan_transformation"]
            center = np.r_[np.array(t["translation"]) * scale * [-1., 1.],
                           p["camera_height"] * t["scale"] * scale]
            camera_errors.append(float(np.linalg.norm(center - station["center"])))
    return dict(rooms=len(original), input_stations=len(camera_errors), source_layouts=len(gt_alignment),
                min_gt_zind_footprint_iou=min(gt_alignment), max_camera_center_delta_m=max(camera_errors),
                inference_to_zind_floor_xyz="(-x,y,z)",
                independent_3d_engine="Manifold3D", independent_2d_engine="Shapely")


def compare_mesh(a, b):
    if a is None or b is None:
        return dict(vertices_exact=False, faces_exact=False, max_abs_vertex_delta_m=None,
                    mismatched_face_indices=None)
    va, vb = np.asarray(a["verts"]), np.asarray(b["verts"])
    fa, fb = np.asarray(a["faces"]), np.asarray(b["faces"])
    return dict(vertices_exact=np.array_equal(va, vb), faces_exact=np.array_equal(fa, fb),
                max_abs_vertex_delta_m=float(np.max(abs(va-vb))) if va.shape == vb.shape else None,
                mismatched_face_indices=int(np.count_nonzero(fa!=fb)) if fa.shape == fb.shape else None)


def valid_mean(values):
    return sum(values) / len(values) if values else None


def verify_export(mode, polygons, stations):
    path = HERE/"geometry"/(mode + ".geojson")
    if not path.is_file():
        return dict(status="not_yet_exported")
    features = {f["id"]:f for f in read(path)["features"]}
    if set(features) != set(polygons):
        raise ValueError(f"Exported room IDs differ in {mode}")
    for rid, polygon in polygons.items():
        xy = np.asarray(polygon.exterior.coords) * [-1., 1.]
        f = features[rid]
        target = [np.asarray(s["center"]) * [-1., 1., 1.] for s in stations[rid]]
        if not shape(f["geometry"]).equals(Polygon(xy)) or not np.array_equal(f["properties"]["camera_xyz_m"], target):
            raise ValueError(f"Exported room or camera geometry differs in {mode}/{rid}")
    return dict(status="exact_polygons_and_camera_coordinates", rooms=len(features))


def verify():
    frozen = BASE/HOUSE/FLOOR
    floor = next(f for f in read(BASE/"manifest.json")["floors"] if (f["house"], f["floor"]) == (HOUSE, FLOOR))
    refs = read(frozen/"reference.json")
    origins = coordinates(refs, floor)
    gt = {r: Polygon(v["footprint"]) for r, v in refs.items()}
    gt_union = unary_union(list(gt.values()))
    exports = {"gt": verify_export("gt", gt, floor["rooms"])}
    old_pred, new_pred = (read(d/"prediction.json") for d in (frozen, HERE))
    latest = read(HERE/"scores.json")
    score_inputs = {"prediction": HERE/"prediction.json", "reference": frozen/"reference.json",
                    "input_cameras": frozen/"input_cameras.json"}
    for name, path in score_inputs.items():
        assert latest["inputs"][name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    old_scores, new_scores = read(frozen/"scores.json")["rooms"], latest["rooms"]
    baseline_floor = read(BASE/"cases"/HOUSE/"metrics.json")
    assert all(set(bundle) == set(MODES) for bundle in (old_pred, new_pred, old_scores, new_scores))
    metadata = {m: {} for m in MODES}
    rows, differences = [], []
    for mode in MODES:
        assert all(set(bundle[mode]) == set(refs) for bundle in (old_pred, new_pred, old_scores, new_scores))
        polygons = {}
        numbers = defaultdict(list)
        num_views = 0
        statuses = Counter()
        for r in refs:
            p, base = new_pred[mode][r], old_pred[mode][r]
            s, previous = new_scores[mode][r], old_scores[mode][r]
            statuses[p["status"]] += 1
            row = dict(room=r, mode=mode, shape=refs[r]["shape"], gt=refs[r]["status"],
                       prediction_status=p["status"], baseline_status=base["status"],
                       **compare_mesh(p.get("mesh"), base.get("mesh")))
            for key in ("status", "gt", "issues"):
                if s.get(key) != previous.get(key):
                    differences.append(dict(mode=mode, room=r, field=key, old=previous.get(key), new=s.get(key)))
            if p["status"] != base["status"] or p["status"] != s["status"]:
                differences.append(dict(mode=mode, room=r, field="prediction status", old=base["status"],
                                        new=p["status"], scored=s["status"]))
            for field in ROOM_FIELDS:
                a, b = s.get(field), previous.get(field)
                row[field] = a
                row["baseline_" + field] = b
                row["delta_" + field] = a - b if a is not None and b is not None else None
                if a != b:
                    differences.append(dict(mode=mode, room=r, field=field, old=b, new=a))
            if p["status"] == "ok":
                v = np.asarray(p["mesh"]["verts"])
                bottom, top = v[::2], v[1::2]
                if bottom[:, 2].mean() > top[:, 2].mean():
                    bottom = top
                poly = Polygon(bottom[:, :2])
                if not poly.is_valid or poly.area <= 0:
                    raise ValueError(f"Invalid bottom face: {mode}/{r}")
                polygons[r] = poly
                row["recomputed_footprint_iou"] = planar_iou(gt[r], poly)
                if "mesh" in refs[r]:
                    row["recomputed_iou3d"] = mesh_iou(solid(refs[r]["mesh"]), solid(p["mesh"]))
            elif p["status"] == "empty_prediction":
                row["recomputed_footprint_iou"] = 0.
                if "mesh" in refs[r]:
                    row["recomputed_iou3d"] = 0.
            for key in ("recomputed_footprint_iou", "recomputed_iou3d", "footprint_iou", "iou3d"):
                if row.get(key) is not None:
                    numbers[key].append(row[key])
            views = [{v["index"]: v for v in q["views"]} for q in (s, previous)]
            assert all(len(x) == len(q["views"]) for x, q in zip(views, (s, previous)))
            valid_views = sum(all(k in v for k in PIXEL_FIELDS) for v in s["views"])
            num_views += valid_views
            row.update(planned_views=8 if "mesh" in refs[r] else 0, valid_views=valid_views)
            pixel_deltas = defaultdict(list)
            for idx in sorted(views[0].keys() | views[1].keys()):
                a, b = [x.get(idx, {}) for x in views]
                for k in (*PIXEL_FIELDS, "issues", "path"):
                    av, bv = a.get(k), b.get(k)
                    if k == "path":
                        av, bv = (Path(x).name if x is not None else None for x in (av, bv))
                    if av != bv:
                        differences.append(dict(mode=mode, room=r, view=idx, field=k, old=bv, new=av))
                    if k in PIXEL_FIELDS and av is not None and bv is not None:
                        pixel_deltas[k].append(abs(av-bv))
            for k in PIXEL_FIELDS:
                row["max_abs_delta_"+k] = max(pixel_deltas[k], default=None)
            rows.append(row)
        subset = [r for r in rows if r["mode"] == mode]
        paired_delta = lambda a, b: max((abs(r[a]-r[b]) for r in subset
                                         if r.get(a) is not None and r.get(b) is not None), default=None)
        metadata[mode] = dict(planned_rooms=len(refs), prediction_statuses=dict(statuses),
                              scored_footprints=len(numbers["footprint_iou"]), scored_3d=len(numbers["iou3d"]),
                              planned_3d=sum("mesh" in x for x in refs.values()), valid_views=num_views,
                              planned_views=8*sum("mesh" in x for x in refs.values()),
                              floor_union_iou=planar_iou(gt_union, unary_union(list(polygons.values()))),
                              room_mean_footprint_iou=valid_mean(numbers["recomputed_footprint_iou"]),
                              room_mean_iou3d=valid_mean(numbers["recomputed_iou3d"]),
                              scorer_room_mean_iou3d=valid_mean(numbers["iou3d"]),
                              max_abs_recomputed_3d_vs_score=paired_delta("iou3d", "recomputed_iou3d"),
                              max_abs_recomputed_2d_vs_score=paired_delta("footprint_iou", "recomputed_footprint_iou"),
                              meshes_with_identical_vertices=sum(r["vertices_exact"] for r in subset),
                              meshes_with_identical_faces=sum(r["faces_exact"] for r in subset),
                              max_abs_vertex_delta_m=max((r["max_abs_vertex_delta_m"] for r in subset
                                                         if r["max_abs_vertex_delta_m"] is not None), default=None))
        comparison = {"floor_union_iou": baseline_floor[mode]["floor_iou"],
                      "room_mean_footprint_iou": baseline_floor[mode]["room_mean"],
                      "room_mean_iou3d": valid_mean([s["iou3d"] for s in old_scores[mode].values() if "iou3d" in s])}
        metadata[mode]["baseline"] = comparison
        metadata[mode]["delta_from_baseline"] = {k: metadata[mode][k] - val for k, val in comparison.items()}
        metadata[mode]["max_abs_pixel_delta"] = {k:max((r["max_abs_delta_"+k] for r in subset
                                                       if r["max_abs_delta_"+k] is not None), default=None)
                                                 for k in PIXEL_FIELDS}
        exports[mode] = verify_export(mode, polygons, floor["rooms"])
    out = dict(house=HOUSE, floor=FLOOR, source_coordinates=origins, checked_geojson=exports, metrics=metadata,
               score_differences=differences, compared_paths_by="official perspective image basename and view index",
               input_sha256={f"{label}_{name}":hashlib.sha256((directory/(name+".json")).read_bytes()).hexdigest()
                             for label, directory in (("rerun", HERE), ("baseline", frozen))
                             for name in ("prediction", "scores")})
    data = io.StringIO(newline="")
    table = csv.DictWriter(data, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    write(HERE/"room_metrics.csv", data.getvalue())
    write(HERE/"summary.json", json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))
    print(json.dumps(metadata), "score differences", len(differences))


if __name__ == "__main__":
    verify()
