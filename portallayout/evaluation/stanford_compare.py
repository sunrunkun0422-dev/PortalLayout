"""Join the frozen Stanford outputs only after predicting, then score matched rooms."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from portallayout.evaluation.stanford_metrics import score_room
from portallayout.evaluation.stanford_views import INDEX, PAIRS, ROOT, RUN, pairs, sha, write

SEEDS = (123, 3407, 2026)
AREAS = tuple(p.stem for p in sorted(INDEX.glob("area_*.json")))
DEST = RUN.parent
GT = PAIRS.with_name("layouts_test.json")
METRICS = ("iou2d", "iou3d", "miss_m2", "extra_m2", "height_error_m")
EPS = 1.e-8


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha(path.read_bytes())


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csvfile = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        csvfile.writeheader()
        csvfile.writerows(rows)


def _mean(values):
    return float(np.mean(values)) if len(values) and None not in values else None


def _diff(x, y):
    return x-y if x is not None and y is not None else None


def aggregate(group, rows):
    summary = dict(group=group, rooms=len(rows))
    for key in METRICS:
        pairs = [(r["portal_"+key], r["poly_"+key]) for r in rows]
        summary["portal_valid_"+key] = sum(a is not None for a, b in pairs)
        summary["poly_valid_"+key] = sum(b is not None for a, b in pairs)
        valid = [(a, b) for a, b in pairs if a is not None and b is not None]
        diff = [a-b for a,b in valid]
        summary["common_"+key] = len(valid)
        summary["portal_"+key] = _mean([a for a,b in valid])
        summary["poly_"+key] = _mean([b for a,b in valid])
        summary["delta_"+key] = _mean(diff)
        if key.startswith("iou"):
            summary["wins_"+key] = sum(d > EPS for d in diff)
            summary["losses_"+key] = sum(d < -EPS for d in diff)
            summary["ties_"+key] = sum(abs(d) <= EPS for d in diff)
            summary["median_delta_"+key] = float(np.median(diff)) if diff else None
            summary["base_"+key] = _mean([r["base_"+key] for r in rows if r["delta_"+key] is not None])
    return summary


def score(cuboid, pred):
    s = score_room(cuboid, pred)
    h = _diff(s["pred_height_m"], s["gt_height_m"])
    s["height_error_m"] = abs(h) if h is not None else None
    return s


def verify_area(area, mode):
    path = RUN / mode / area
    meta = read(path/"inference.json")
    rooms, records = pairs(area)
    keys = [r["scene"] for r in rooms]
    assert meta["rooms"] == keys and meta["area"] == area
    assert meta["manifest_sha256"] == digest(INDEX/(area+".json"))
    assert meta["pairs_sha256"] == digest(PAIRS)
    assert meta["predictions_sha256"] == digest(path/"predictions.json")
    assert meta["global_seed"] == 1 and meta["group_seed"] == AREAS.index(area)+1
    assert meta["layout_gt_passed_to_forward"] is False
    pred = read(path/"predictions.json")
    assert [r["scene"] for r in pred] == keys
    return meta, {r["scene"]:r for r in pred}


def audit_views(area, meta):
    folder = RUN/"views"/area/"persp"
    info = read(folder/"inputs.json")
    assert info["index_sha256"] == meta["manifest_sha256"]
    assert info["images_sha256"] == meta["pairs_sha256"]
    hashes = {}
    for name, expected in info["sha256"].items():
        path = folder / ("pose" if name.endswith(".json") else "rgb") / name
        assert digest(path) == expected
        hashes[str(path.relative_to(RUN/"views"))] = expected
    assert sha(json.dumps(hashes, sort_keys=True).encode()) == meta["views_sha256"]
    return len(hashes)


def check_stock(gt, area="area_3"):
    base, ref = verify_area(area, "poly_stock")
    checks = {}
    for mode in ("poly", "poly_full", "poly_stream"):
        if not (RUN/mode/area/"inference.json").exists():
            continue
        meta, pred = verify_area(area, mode)
        for key in ("checkpoint","config","poly_commit","views_sha256","group_seed","global_seed"):
            assert meta[key] == base[key]
        values = []
        for key in ref:
            a,b = (score(gt[key], p[key]) for p in (ref, pred))
            values.append(dict(scene=key, faces_equal=ref[key]["faces"] == pred[key]["faces"],
                               mesh_equal=ref[key] == pred[key],
                               delta_iou2d=b["iou2d"]-a["iou2d"], delta_iou3d=b["iou3d"]-a["iou3d"]))
        checks[mode] = dict(rooms=values, equal=sum(t["mesh_equal"] for t in values),
                            max_abs_iou2d=max(abs(t["delta_iou2d"]) for t in values),
                            max_abs_iou3d=max(abs(t["delta_iou3d"]) for t in values))
    return checks


def compare():
    gt = read(GT)
    released = read(PAIRS)
    assert len(gt) == len(released) == 160
    assert list(r["scene"] for r in released) == PAIRS.with_name("scenes_test.txt").read_text().splitlines()
    assert digest(GT) == digest(ROOT.parent/"MultiViewRoomLayout/dataset/2d3ds/layouts_test.json")
    contract = read(RUN/"portal/contract.json")
    assert contract["pairs"] == digest(PAIRS)
    for name, expected in contract["sources"].items():
        assert digest(ROOT/name) == expected, name
    portal = {}
    for seed in SEEDS:
        rows = read(RUN/"portal"/f"predictions_{seed}.json")
        assert [r["scene"] for r in rows] == [r["scene"] for r in released]
        portal[seed] = {r["scene"]:r for r in rows}
    summaries, results, long, detail = {}, [], [], []
    camera_heights = []
    for area in AREAS:
        meta, poly = verify_area(area, "poly_stream")
        assert audit_views(area, meta) == 16*len(poly)+1
        summaries[area] = meta
        rooms, records = pairs(area)
        for room in rooms:
            key = room["scene"]
            ids = [n.split("_")[1] for n in room["images"]]
            centers = [records[uid]["center_xyz_m"] for uid in ids]
            label = gt[key]
            # Evaluation-only scale diagnostic. The value never reaches prediction.
            for center in centers:
                local = np.asarray(label["R"]) @ center + label["t"]
                camera_heights.append(float(local[2] + label["s"][2]/2))
            p = score(label, poly[key])
            row = dict(scene=key, area=area, category=key.split(":")[1].rsplit("_",1)[0],
                       camera_1=ids[0], camera_2=ids[1], gt_area_m2=p["gt_area_m2"],
                       gt_height_m=p["gt_height_m"], poly_status=p["status"])
            scores = dict(poly=p)
            for seed in SEEDS:
                current = portal[seed][key]
                assert current["ids"] == ids
                row[f"choice_{seed}"] = current["choice"]
                row[f"changed_columns_{seed}"] = current["changed"]
                for mode,method in (("base","base"),("adaptive","portal")):
                    s = score(label, current[mode])
                    scores[f"{method}_{seed}"] = s
                    row[f"{method}_{seed}_status"] = s["status"]
                    row[f"{method}_{seed}_iou2d"] = s["iou2d"]
                    row[f"{method}_{seed}_iou3d"] = s["iou3d"]
            for name,s in scores.items():
                long.append(dict(scene=key,method=name,**{k:v for k,v in s.items() if k not in ("gt_xy","pred_xy")}))
            for metric in METRICS:
                row["poly_"+metric] = p[metric]
                for method in ("portal", "base"):
                    row[method+"_"+metric] = _mean([scores[f"{method}_{seed}"][metric] for seed in SEEDS])
                row["delta_"+metric] = _diff(row["portal_"+metric], p[metric])
            results.append(row)
            detail.append(dict(scene=key, centers=centers, gt=p["gt_xy"],
                               scores={k:{m:v[m] for m in ("iou2d","iou3d","pred_xy","status")} for k,v in scores.items()}))
    assert len(set(r["scene"] for r in results)) == len(results) == 160
    for field in ("poly_commit","checkpoint","config","forward","source_sha256"):
        assert all(m[field]==summaries[AREAS[0]][field] for m in summaries.values())
    groups = [aggregate("all", results)]
    for col in ("area","category"):
        for name in sorted(set(r[col] for r in results)):
            groups.append(aggregate(name, [r for r in results if r[col]==name]))
    groups.append(aggregate("non_office", [r for r in results if r["category"] != "office"]))
    for seed in SEEDS:
        subset = [dict(r, **{"portal_"+k:r[f"portal_{seed}_"+k] for k in ("iou2d","iou3d")}) for r in results]
        item = aggregate(f"seed_{seed}", subset)
        groups.append({k:v for k,v in item.items() if k in ("group","rooms") or
                       (k.endswith(("iou2d","iou3d")) and not k.startswith("base_"))})
    sensitivity = [aggregate("omit_"+area,[r for r in results if r["area"]!=area]) for area in AREAS]
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in [
        *sorted((ROOT/"portallayout/evaluation").glob("stanford_*.py")),
        *sorted((ROOT/"tools").glob("*stanford*.py")), *sorted((RUN/"portal").glob("predictions_*.json"))]}
    stock = check_stock(gt)
    assert stock["poly_stream"]["equal"] == len(stock["poly_stream"]["rooms"]) == 6
    rerun = {}
    for area in AREAS:
        if (RUN/"poly_full"/area/"inference.json").exists():
            previous, _ = verify_area(area, "poly_full")
            rerun[area] = previous["predictions_sha256"] == summaries[area]["predictions_sha256"]
    for filename, value in summaries[AREAS[0]]["source_sha256"].items():
        source = (ROOT/"experiments/polylayout_four_view" if filename == "polylayout_backend.py"
                  else ROOT/"portallayout/evaluation")/filename
        assert digest(source) == value
    heights = dict(median_m=float(np.median(camera_heights)),
                   prior_mae_m=float(np.mean(np.abs(np.asarray(camera_heights)-contract["height_m"]))),
                   count=len(camera_heights))
    summary = dict(gt_camera_height_diagnostic=heights, groups=groups, omit_area=sensitivity, status=Counter(x["status"] for x in long),
                   triggers=sum(r[f"changed_columns_{s}"]>0 for r in results for s in SEEDS),
                   choices=Counter(r[f"choice_{s}"] for r in results for s in SEEDS),
                   stock_check=stock, replay_matches=rerun, labels_sha256=digest(GT), hashes=hashes,
                   portal=contract, rays=read(RUN/"portal/rays.json"), poly=summaries)
    write(DEST/"summary.json", summary)
    write(RUN/"detail.json", detail)
    table(DEST/"rooms.csv", results)
    table(DEST/"groups.csv", groups)
    table(DEST/"scores.csv", long)
    print(json.dumps(groups[0], indent=2))
    print(summary["status"], summary["choices"])
