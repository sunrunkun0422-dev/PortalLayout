"""Re-score released SALVe/MHNet predictions on a house-disjoint ZInD split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon
from shapely.errors import ShapelyError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from portallayout.opening_benchmark.circular import CircularInterval
from portallayout.opening_benchmark.data import project_segment
from portallayout.opening_benchmark.metrics import instance_assignment

CATEGORIES = {"window": "windows", "door": "doors", "opening": "openings"}
THRESHOLD = 0.7
PAPER = {"window": [.94, .89, .91], "door": [.87, .91, .89], "opening": [.78, .59, .67]}
DATA_ERRORS = (TypeError, ValueError, KeyError, IndexError, ShapelyError)


def project_contour(points, epsilon):
    """RDP with vectorized point-to-line distances, as in SALVe's rdp.rdp."""
    keep = {0, len(points) - 1}
    spans = [(0, len(points) - 1)]
    while spans:
        start, end = spans.pop()
        if end - start <= 1:
            continue
        delta = points[end] - points[start]
        offsets = points[start + 1:end] - points[start]
        if np.array_equal(points[end], points[start]):
            distances = np.linalg.norm(offsets, axis=1)
        else:
            distances = abs(delta[0] * offsets[:, 1] - delta[1] * offsets[:, 0]) / np.linalg.norm(delta)
        farthest = int(np.argmax(distances))
        if distances[farthest] > epsilon:
            pivot = start + 1 + farthest
            keep.add(pivot)
            spans.extend([(start, pivot), (pivot, end)])
    return points[sorted(keep)]


def layout_result(pano, pred, check_rdp):
    from salve.dataset.mhnet_prediction import RAMER_DOUGLAS_PEUCKER_EPSILON
    from salve.utils.zind_pano_utils import convert_points_px_to_worldmetric

    if pano["camera_height"] != 1:
        raise ValueError("unexpected_camera_height")
    gt_xy = np.asarray(pano["layout_raw"]["vertices"], dtype=float) * [-1, 1]
    if gt_xy.ndim != 2 or gt_xy.shape[1] != 2 or not np.isfinite(gt_xy).all():
        raise ValueError("invalid_gt_vertices")
    width, height = pred["image_width"], pred["image_height"]
    boundary = np.asarray(pred["room_shape"]["raw_predictions"]["floor_boundary"], dtype=float)
    if boundary.shape != (width,) or width != 2 * height or not np.isfinite(boundary).all():
        raise ValueError("invalid_floor_boundary")
    y = np.round(boundary)
    if np.any(y <= (height - 1) / 2):
        raise ValueError("floor_at_or_above_horizon")
    clipped = int(np.count_nonzero(y >= height))
    # Upstream performs the same clipping inside zind_pixel_to_sphere.
    pixels = np.column_stack((np.arange(width), np.minimum(y, height - 1)))
    points = convert_points_px_to_worldmetric(pixels, width, 1.0)[:, :2]
    contour = project_contour(points, RAMER_DOUGLAS_PEUCKER_EPSILON)
    if check_rdp:
        import rdp
        if not np.array_equal(contour, rdp.rdp(points, epsilon=RAMER_DOUGLAS_PEUCKER_EPSILON)):
            raise AssertionError("optimized RDP and upstream RDP differ")
    gt = Polygon(gt_xy)
    est = Polygon(contour)
    for name, poly in (("raw_gt", gt), ("prediction", est)):
        if not poly.is_valid or poly.is_empty or poly.area <= 0:
            raise ValueError(name + "_polygon_invalid")
    area = gt.intersection(est).area
    return {"status": "ok", "iou": area / (gt.area + est.area - area),
            "gt_area": gt.area, "pred_area": est.area, "clipped_bottom_columns": clipped}


def wdo_result(pano, pred, category):
    from salve.dataset.mhnet_prediction import MHNetDWO, merge_wdos_straddling_img_border

    raw = pano["layout_raw"][CATEGORIES[category]]
    if len(raw) % 3:
        raise ValueError("incomplete_gt_triplet")
    gt = []
    for i in range(0, len(raw), 3):
        interval = project_segment(raw[i:i+2])
        gt.append(dict(instance_id=str(i//3), category=category, **interval.as_dict()))
    native = []
    for pair in pred["wall_features"][category]:
        if len(pair) != 2 or not all(0 <= v <= 1 and np.isfinite(v) for v in pair):
            raise ValueError("invalid_native_wdo_endpoints")
        native.append(MHNetDWO.from_json(pair))
    predictions = []
    for i, item in enumerate(merge_wdos_straddling_img_border(native)):
        interval = CircularInterval(item.s % 1, item.e % 1, item.s == 0 and item.e == 1)
        predictions.append(dict(candidate_id=str(i), category=category, **interval.as_dict()))
    pairs = instance_assignment(gt, predictions, threshold=THRESHOLD)
    return {"status": "ok" if predictions else "no_candidates", "gt": len(gt), "pred": len(predictions),
            "tp": len(pairs), "matches": [[a["instance_id"], a["candidate_id"], a["iou"]] for a in pairs]}


def score(pano, pred_path, check_rdp):
    try:
        pred = json.loads(pred_path.read_bytes())["predictions"]
    except (OSError, ValueError, KeyError) as exc:
        missing = {"status": "prediction_missing" if isinstance(exc, FileNotFoundError) else "read_failed",
                   "reason": str(exc)}
        return {"wdo": dict.fromkeys(CATEGORIES, missing), "layout": missing}
    scores = {}
    for category in CATEGORIES:
        try:
            scores[category] = wdo_result(pano, pred, category)
        except DATA_ERRORS as exc:
            scores[category] = {"status": "conversion_failed", "reason": str(exc)}
    try:
        layout = layout_result(pano, pred, check_rdp)
    except DATA_ERRORS as exc:
        layout = {"status": "conversion_failed", "reason": str(exc)}
    return {"wdo": scores, "layout": layout}


def summarize(rows):
    aggregates = {}
    for category in CATEGORIES:
        observations = [r["wdo"][category] for r in rows]
        known = [r for r in observations if r["status"] in ("ok", "no_candidates")]
        tp, gt, pred = (sum(r[key] for r in known) for key in ("tp", "gt", "pred"))
        aggregates[category] = {"tp": tp, "fp": pred - tp, "fn": gt - tp, "gt": gt, "pred": pred,
                                "precision": tp / pred if pred else None, "recall": tp / gt if gt else None,
                                "f1": 2 * tp / (pred + gt) if pred + gt else None, "pano_scored": len(known),
                                "pano_status": dict(Counter(r["status"] for r in observations))}
    ious = [r["layout"]["iou"] for r in rows if r["layout"]["status"] == "ok"]
    return {"pano_planned": len(rows), "floor_count": len({(r["house"], r["floor"]) for r in rows}),
            "pano_with_all_four_metrics": sum(all(r["wdo"][c]["status"] in ("ok", "no_candidates")
                                                for c in CATEGORIES) and r["layout"]["status"] == "ok" for r in rows),
            "wdo": aggregates, "layout": {"pano_scored": len(ious), "mean_iou": np.mean(ious) if ious else None,
            "median_iou": np.median(ious) if ious else None,
            "pano_status": dict(Counter(r["layout"]["status"] for r in rows))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT.parent / "zind/data")
    parser.add_argument("--salve-root", type=Path, default=ROOT.parent / "salve")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--houses", nargs="+", help="restrict validation smoke to these official validation houses")
    parser.add_argument("--check-rdp", action="store_true", help="verify numpy RDP against upstream per floor's first pano")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.salve_root.resolve()))
    from salve.dataset.zind_partition import DATASET_SPLITS
    houses = sorted(args.houses or DATASET_SPLITS[args.split])
    if len(set(houses)) != len(houses) or not set(houses) <= set(DATASET_SPLITS[args.split]):
        parser.error("houses must be unique members of the selected split")
    if args.houses and args.split != "val":
        parser.error("test evaluates the full official split")
    records = []
    for house in houses:
        data = json.loads((args.raw_root / house / "zind_data.json").read_bytes())
        for floor, complete_rooms in sorted(data["merger"].items()):
            n = 0
            for complete in complete_rooms.values():
                for partial in complete.values():
                    for pano_id, pano in sorted(partial.items()):
                        image = Path(pano["image_path"])
                        pred = args.salve_root / "data/ZInD_HorizonNet_predictions/horizon_net" / house / image.with_suffix(".json").name
                        scores = score(pano, pred, args.check_rdp and n == 0)
                        records.append({"house": house, "floor": floor, "pano_id": pano_id, "image": str(image),
                                        "is_primary": pano["is_primary"], **scores})
                        n += 1
    rows = sorted(records, key=lambda r: (r["house"], r["floor"], r["image"]))
    ids = [(r["house"],r["image"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate panorama in manifest")
    summary = {"split": args.split, "house_count": len(houses), "houses": houses, **summarize(rows),
               "iou_threshold": THRESHOLD, "wdo_aggregation": "pooled instances per category, one-to-one maximum-cardinality circular assignment",
               "layout_protocol": "panorama arithmetic mean, camera height 1, rounded dense floor boundary, SALVe projection and RDP epsilon 0.02, raw GT reflected in x, polygon area IoU",
               "paper": {"layout_mean": .85, "wdo_precision_recall_f1": PAPER},
               "exposure": "released MHNet predictions; original per-image evaluation IDs and evaluator not supplied",
               "source": {"raw_root": str(args.raw_root.resolve()), "salve_root": str(args.salve_root.resolve()),
                          "gt": "merger.layout_raw", "pred": "released ZInD_HorizonNet_predictions/horizon_net",
                          "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    args.output.mkdir(parents=True, exist_ok=True)
    data = ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows)
    summary["per_pano_sha256"] = hashlib.sha256(data.encode()).hexdigest()
    (args.output / "per_pano.jsonl").write_text(data)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: summary[key] for key in ("split", "house_count", "floor_count", "pano_planned", "wdo", "layout")}, indent=2))


if __name__ == "__main__":
    main()
