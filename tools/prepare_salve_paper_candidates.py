"""Freeze ZInD floor membership and export label-free MHNet SE(2) hypotheses.

Run with the SALVe Python environment. Each NPZ contains a candidate's panorama
IDs, W/D/O indices, orientation and rigid transform (cos, sin, tx, ty) from
panorama i1 to i2. No ground-truth poses or class labels enter the generator.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


CLASSES = ("door", "window", "opening")
DEFAULT_PREDS = Path("../salve/data/ZInD_HorizonNet_predictions")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def build_manifest(raw, preds, partition, split, houses):
    partition_ids = json.loads(partition.read_text())[split]
    if houses and not set(houses) <= set(partition_ids):
        raise ValueError("Requested building outside split")
    floors = []
    for house in sorted(houses or partition_ids):
        annotation_path = raw / house / "zind_data.json"
        annotation = json.loads(annotation_path.read_text())
        angle_file = preds / "vanishing_angle" / (house + ".json")
        angles = json.loads(angle_file.read_text()) if angle_file.is_file() else {}
        scales = annotation["scale_meters_per_coordinate"]
        known = [s for s in scales.values() if s is not None]
        for floor, groups in sorted(annotation["merger"].items()):
            images = sorted(p["image_path"] for group in groups.values()
                            for room in group.values() for p in room.values())
            stems = [Path(p).stem for p in images]
            floor_scale = scales[floor]
            scale_source = "floor"
            if floor_scale is None:
                floor_scale = float(np.mean(known)) if known else 3.5083
                scale_source = "same_house_mean" if known else "salve_constant"
            floors.append(dict(house=house, floor=floor, images=images,
                               meters_per_coordinate=floor_scale, scale_source=scale_source,
                               missing_rgb=[p for p in images if not (raw / house / p).is_file()],
                               missing_mhnet=[s for s in stems if not (preds / "horizon_net" / house / (s + ".json")).is_file()],
                               missing_vp=[s for s in stems if s not in angles]))
    return floors


def load_segments(pred_file, image):
    from salve.dataset.mhnet_prediction import MHNetPanoStructurePrediction
    from salve.utils.zind_pano_utils import convert_points_px_to_worldmetric

    pred = MHNetPanoStructurePrediction.from_json_fpath(pred_file, image)
    if (pred.image_width, pred.image_height) != (1024, 512):
        raise ValueError("Unexpected resolution for SALVe endpoint projection")
    result = []
    for cls in CLASSES:
        instances = getattr(pred, cls + "s")
        if not instances:
            result.append([])
            continue
        u = np.clip(np.array([(w.s, w.e) for w in instances]).ravel() * 1024, 0, 1023)
        pixels = np.column_stack((u, pred.floor_boundary[np.rint(u).astype(int)]))
        ends = convert_points_px_to_worldmetric(pixels, 1024, 1.0)[:, :2].reshape(-1, 2, 2)
        segments = []
        for a, b in ends:
            dx, dy = b - a
            width = math.hypot(dx, dy)
            if not np.isfinite(width):
                raise ValueError("Invalid projected W/D/O segment")
            segments.append((width, math.atan2(dy, dx), a * 0.6 + b * 0.4, b * 0.6 + a * 0.4))
        result.append(segments)
    return result


def pair_candidates(segments1, segments2):
    from salve.utils.wdo_alignment import MIN_ALLOWED_INFERRED_WDO_WIDTH_RATIO

    keys, poses = [], []
    for category, (left, right) in enumerate(zip(segments1, segments2)):
        for j, (width1, angle1, center1, _) in enumerate(left):
            for k, (width2, angle2, center2, reverse_center2) in enumerate(right):
                if min(width1, width2) <= 0 or min(width1, width2) < MIN_ALLOWED_INFERRED_WDO_WIDTH_RATIO * max(width1, width2):
                    continue
                for flipped in range(1 if CLASSES[category] == "window" else 2):
                    theta = angle2 - angle1 + flipped * math.pi
                    c, s = math.cos(theta), math.sin(theta)
                    x, y = center1
                    dest = reverse_center2 if flipped else center2
                    # Upstream fits a 5-point closed W/D/O polygon. Endpoint 1
                    # occurs three times and endpoint 2 twice in its centroid.
                    poses.append((c, s, dest[0] - c * x + s * y, dest[1] - s * x - c * y))
                    keys.append((category, j, k, flipped))
    if not poses:
        return [], []
    values = np.asarray(poses, dtype=np.float32)
    # Mirror upstream prune_to_unique_sim2_objs (np.allclose on R then t,
    # keep the first surviving hypothesis in file order).
    same = np.all(np.isclose(values[:, None, :], values[None, :, :]), axis=2)
    keep = []
    for i in range(len(values)):
        if not keep or not np.any(same[i, keep]):
            keep.append(i)
    return [keys[i] for i in keep], values[keep]


def export_floor(job):
    row, raw, preds, output, code_digest = job
    house, floor = row["house"], row["floor"]
    folder = output / "candidates"
    path = folder / f"{house}_{floor}.npz"
    try:
        if row["missing_mhnet"]:
            raise FileNotFoundError("MHNet input missing")
        pred_paths = [preds / "horizon_net" / house / (Path(im).stem + ".json") for im in row["images"]]
        signature = hashlib.sha256(code_digest)
        for pred_path in pred_paths:
            signature.update(pred_path.name.encode())
            signature.update(hashlib.sha256(pred_path.read_bytes()).digest())
        fingerprint = signature.hexdigest()
        cached = False
        if path.is_file():
            with np.load(path) as data:
                cached = str(data["signature"]) == fingerprint
                if cached:
                    return dict(house=house, floor=floor, status="ok", candidates=len(data["keys"]),
                                pairs_with_candidates=int(data["pairs_with_candidates"]))
        segments = {}
        for im, pred_path in zip(row["images"], pred_paths):
            i = int(Path(im).stem.rsplit("_", 1)[1])
            if i in segments:
                raise ValueError("Duplicate pano ID on this floor")
            segments[i] = load_segments(pred_path, raw / house / im)
        all_keys, all_poses = [], []
        pairs = 0
        for i1, i2 in itertools.combinations(sorted(segments), 2):
            if house == "0006" and 7 in (i1, i2):  # Upstream annotated training-only exception.
                continue
            keys, poses = pair_candidates(segments[i1], segments[i2])
            if len(keys):
                all_keys.extend((i1, i2, *key) for key in keys)
                all_poses.extend(poses)
                pairs += 1
        temp = path.with_suffix(".partial")
        with temp.open("wb") as f:
            np.savez_compressed(f, keys=np.array(all_keys, dtype=np.int32).reshape(-1, 6),
                                poses=np.array(all_poses, dtype=np.float32).reshape(-1, 4),
                                pairs_with_candidates=pairs, signature=fingerprint)
        os.replace(temp, path)
        return dict(house=house, floor=floor, status="ok", candidates=len(all_keys), pairs_with_candidates=pairs)
    except (KeyError, ValueError, OSError, IndexError, AssertionError) as exc:
        return dict(house=house, floor=floor, status="generation_failed", candidates=None,
                    pairs_with_candidates=None, error=f"{type(exc).__name__}: {exc}")


def check_fixture(blob, fixture):
    truth = {}
    for tag in ("gt_alignment_approx", "incorrect_alignment"):
        for path in (fixture / tag).glob("*.json"):
            truth[path.stem] = json.loads(path.read_text())
    if not truth:
        raise ValueError("Empty fixture")
    error = 0.0
    with np.load(blob) as data:
        for key, pose in zip(data["keys"], data["poses"]):
            i1, i2, kind, j, k, flip = key
            name = f"{i1}_{i2}__{CLASSES[kind]}_{j}_{k}_{'rotated' if flip else 'identity'}"
            expected = truth.pop(name)
            target = [expected["R"][0], expected["R"][2], *expected["t"]]
            error = max(error, np.max(np.abs(pose - target)))
            np.testing.assert_allclose(pose, target, rtol=1e-5, atol=1e-6)
        if truth:
            raise ValueError("Missing neutral hypotheses from fixture")
        return dict(checked=len(data["keys"]), max_abs_component_error=float(error))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("train", "val", "test"), required=True)
    p.add_argument("--houses", nargs="+")
    p.add_argument("--raw", type=Path, default=Path("../zind/data"))
    p.add_argument("--partition", type=Path, default=Path("../zind/zind_partition.json"))
    p.add_argument("--preds", type=Path, default=DEFAULT_PREDS)
    p.add_argument("--salve-root", type=Path, default=Path("../salve"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check-fixture", type=Path, help="Optional official 0000/floor_01 regression files")
    args = p.parse_args()
    sys.path.insert(0, str(args.salve_root.resolve()))
    from salve.dataset.zind_partition import DATASET_SPLITS
    if set(DATASET_SPLITS[args.split]) != set(json.loads(args.partition.read_text())[args.split]):
        raise ValueError("SALVe and ZInD split disagree")
    floors = build_manifest(args.raw, args.preds, args.partition, args.split, args.houses)
    write_json(args.output / "manifest.json", floors)
    (args.output / "candidates").mkdir(exist_ok=True)
    sources = [Path(__file__), *[args.salve_root / name for name in (
        "salve/dataset/mhnet_prediction.py", "salve/utils/zind_pano_utils.py", "salve/utils/wdo_alignment.py")]]
    code_digest = hashlib.sha256(b"".join(f.read_bytes() for f in sources)).digest()
    jobs = [(row, args.raw, args.preds, args.output, code_digest) for row in floors]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = list(pool.map(export_floor, jobs))
    write_json(args.output / "candidate_counts.json", result)
    summary = dict(split=args.split, houses=len({r["house"] for r in floors}), floors=len(floors),
                   panoramas=sum(len(r["images"]) for r in floors),
                   completed=sum(r["status"] == "ok" for r in result),
                   candidate_count=sum(r["candidates"] or 0 for r in result),
                   keys=["i1", "i2", "wdo_type_0door_1window_2opening", "wdo_index1", "wdo_index2", "rotated"],
                   poses=["cos_yaw", "sin_yaw", "tx", "ty"], transform="i2_T_i1, SE(2), camera-height units")
    if args.check_fixture:
        summary["fixture"] = check_fixture(args.output / "candidates/0000_floor_01.npz", args.check_fixture)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    if summary["completed"] != len(floors):
        sys.exit(1)


if __name__ == "__main__":
    main()
