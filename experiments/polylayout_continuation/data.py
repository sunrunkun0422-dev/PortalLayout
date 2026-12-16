"""Prepare frozen four-view observations and separate geometric ray supervision.

The model inputs are the camera geometry and the first-stage RGB predictions.
Every other annotation, including ray support, is reserved for losses or scoring.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from shapely.geometry import Point, Polygon

from experiments.polylayout_four_view import dataset


DEFAULT_ROOT = Path(__file__).parent / "runs" / "first"
SEED = 1
MARGIN_M = .25
ENDPOINT_MARGIN_M = .05
CACHE = "a5aaaec0b75815630bd0b2948157aa48543b1e690c22f6c6e2f05e4283e283a4"
EARLY_CACHE = "2c112e5c9520f6719da4999eccdc3c482384e5ec60a53a3a43435947cb361e94"
EXPECTED = {"train": (1722, 981), "val": (210, 118), "test": (362, 139),
            "target_train": (183, 161), "target_val": (19, 18), "target_test": (18, 17),
            "hidden_test": (250, 138), "simple_test": (94, 51)}


def _hits(center, rays, segments):
    """First forward intersection of a ray with any finite segment, in metres."""
    if not len(segments):
        return np.full(len(rays), np.inf)
    lines = np.asarray(segments, dtype=np.float64)
    delta = lines[:, 0] - center
    edge = lines[:, 1] - lines[:, 0]
    x, y = rays[:, :1], rays[:, 1:]
    denominator = x * edge[:, 1] - y * edge[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (delta[:, 0] * edge[:, 1] - delta[:, 1] * edge[:, 0]) / denominator
        offset = (delta[:, 0] * y - delta[:, 1] * x) / denominator
    hit = ((abs(denominator) > 1e-10) & (depth > 1e-7)
           & (offset >= -1e-9) & (offset <= 1 + 1e-9))
    return np.where(hit, depth, np.inf).min(axis=1)


def _edges(ring):
    xy = np.asarray(ring, dtype=float)
    if np.array_equal(xy[0], xy[-1]):
        xy = xy[:-1]
    return np.stack([xy, np.roll(xy, -1, axis=0)], axis=1)


def _inside(ring, center):
    if ring is None or len(ring) < 3:
        return False
    poly = Polygon(ring)
    return poly.is_valid and poly.contains(Point(center))


def _continuation(center, rays, gt, valid, local, sides):
    """Supervise crossing the camera's first partial-room boundary, not door state."""
    labels = np.full(len(gt), -1, np.int8)
    if not _inside(local, center):
        return labels
    wall = _hits(center, rays, _edges(local))
    matched = _hits(center, rays, [s["xy"] for s in sides if s["status"] == "matched"])
    uncertain = _hits(center, rays, [s["xy"] for s in sides if s["status"] != "matched"])
    reliable = valid & np.isfinite(wall) & (uncertain > wall + MARGIN_M)
    if sides:
        endpoints = np.asarray([s["xy"] for s in sides]).reshape(-1, 2)
        points = center + np.where(np.isfinite(wall), wall, 0.)[:, None] * rays
        distance = np.linalg.norm(points[:, None] - endpoints, axis=-1)
        reliable &= distance.min(axis=1) > ENDPOINT_MARGIN_M
    labels[reliable & (abs(gt - wall) <= MARGIN_M) & (matched > wall + MARGIN_M)] = 0
    labels[reliable & (abs(matched - wall) <= MARGIN_M) & (gt > matched + MARGIN_M)] = 1
    return labels


def _targets(room, view_ids, centers, rays, supervised):
    """Complete first hits and geometry-only visibility. Unknown labels stay masked."""
    polygon = room["room_polygon"]
    walls = _edges(polygon)
    obstacles = [loop for loop in room.get("internal", []) if loop and len(loop) >= 3]
    blockers = [edge for loop in obstacles for edge in _edges(loop)]
    gt = np.zeros(rays.shape[:2], dtype=np.float64)
    valid = np.zeros_like(gt, dtype=bool)
    continuation = np.full(gt.shape, -1, np.int8)
    inside = [_inside(polygon, c) and not any(_inside(x, c) for x in obstacles) for c in centers]
    for i, (pid, c, directions) in enumerate(zip(view_ids, centers, rays)):
        if not inside[i]:
            continue
        depth = _hits(c, directions, walls)
        gt[i] = np.where(np.isfinite(depth), depth, 0.)
        view = room["panos"][pid]
        visible = view.get("visible")
        if not _inside(visible, c):
            continue
        observed = _hits(c, directions, _edges(visible))
        valid[i] = (np.isfinite(depth) & (abs(observed - depth) <= MARGIN_M)
                    & (_hits(c, directions, blockers) >= depth - 1e-6))
        if supervised:
            region = view["region"]
            sides = [s for s in room["graph"]["side_openings"] if s["region"] == region]
            continuation[i] = _continuation(c, directions, depth, valid[i],
                                             room["region_polygons"].get(region), sides)

    # Count sight lines to the exact same GT point, avoiding nearest-column errors.
    points = (centers[:, None] + gt[..., None] * rays).reshape(-1, 2)
    support = np.zeros(len(points), np.uint8)
    for i, c in enumerate(centers):
        if inside[i]:
            delta = points - c
            distance = np.linalg.norm(delta, axis=-1)
            sight = delta / np.maximum(distance[:, None], 1e-8)
            support += (distance > 1e-7) & (_hits(c, sight, walls) >= distance - 1e-6)
    count = support.reshape(gt.shape)
    count[~valid] = 0
    return dict(gt=gt, valid=valid, continuation=continuation, visibility_count=count,
                weak=(count >= 1) & (count <= 2))


def _inputs(views, observations):
    ids = np.array([v["id"] for v in views])
    centers = np.array([v["center"] for v in views], dtype=np.float64)
    rays = np.array([v["rays"] for v in observations], dtype=np.float64)
    if (rays.shape != (4, 256, 2) or not np.allclose(np.linalg.norm(rays, axis=-1), 1.)
            or not np.allclose(centers, [v["center"] for v in observations], atol=1e-8, rtol=0)):
        raise ValueError("Cached observation geometry does not match the four posed stations")
    opening_mask = np.zeros((4, 256), bool)
    for i, obs in enumerate(observations):
        for start, end in obs["raw_intervals"]:
            opening_mask[i, (np.arange((end - start) % 256 + 1) + start) % 256] = True
    arrays = {}
    for key, field in (("near", "enclosed"), ("far", "extended"), ("prob", "opening_probability")):
        data = np.asarray([v[field] for v in observations], dtype=np.float64)
        if data.shape != (4, 256) or not np.isfinite(data).all():
            raise ValueError("Invalid frozen observation: " + field)
        arrays[key] = data
    ceiling = np.asarray([v["ceiling_m"] for v in observations], dtype=np.float64)
    return dict(centers=centers, rays=rays, view_ids=ids, opening_mask=opening_mask,
                ceiling=ceiling, **arrays)


def _observations(views, root, contract):
    from experiments.polylayout_four_view import observation_client, observe
    key = observe.view_key(views)
    # Only the frozen RGB outputs are reused. Earlier caches also contain a
    # proposal computed by an obsolete method, which is never used here.
    allowed = [contract, EARLY_CACHE] if contract == CACHE else [contract]
    for cache in allowed:
        path = observe.DEFAULT_RUN / "observations" / cache / (key + ".json")
        if path.is_file():
            record = json.loads(path.read_text())
            if record["views_hash"] != key:
                raise ValueError("Stale view cache: " + str(path))
            return record["observations"], cache
    record = observation_client.observe(views, root / "rgb_cache", "cuda", contract)
    return record["observations"], "local_rgb_cache"


def _atomic_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        np.savez(stream, **arrays)
    os.replace(stream.name, path)


def load(root, uid):
    """Return numeric or Unicode arrays, including scoring-only annotations."""
    with np.load(Path(root) / "rooms" / (uid + ".npz"), allow_pickle=False) as data:
        return dict(data)


def _target(case):
    return case["subgroup"]["complex"] and not case["truth"]["raw_opening_count"]


def _group(case, target_houses):
    split = case["split"]
    if _target(case):
        return "target_" + split
    if split == "test":
        return "hidden_test" if case["subgroup"]["complex"] else "simple_test"
    if case["house"] not in target_houses and case["truth"]["openings"]:
        return split
    return None


def prepare(root):
    from experiments.polylayout_four_view import frontend, observe
    root = Path(root)
    contract = observe.observation_contract("cuda")
    files = [dataset.MANIFEST / "all_rooms.jsonl", dataset.MANIFEST / "room_index.jsonl",
             Path(dataset.__file__), Path(__file__)]
    inputs = dict(seed=SEED, margin_m=MARGIN_M, endpoint_margin_m=ENDPOINT_MARGIN_M,
                  frontend=contract, weights=frontend.CHECKPOINT_SHA256,
                  files={p.name: observe.digest(p) for p in files})
    fingerprint = hashlib.sha256(observe.hashed(inputs).encode())
    manifest = {name: [] for name in EXPECTED}
    stats = {"train": Counter(), "val": Counter()}
    caches = Counter()
    with files[1].open() as stream:
        index = {row["uid"]: row for row in map(json.loads, stream)}
    with files[0].open("rb") as stream:
        for split in ("val", "train", "test"):
            cases = list(dataset.iter_cases(split, seed=SEED))
            held_out = {case["house"] for case in cases if _target(case)}
            for case in cases:
                group = _group(case, held_out)
                if group is None:
                    continue
                uid = case["uid"]
                ref = index[uid]
                stream.seek(ref["offset"])
                room = json.loads(stream.read(ref["length"]))
                if room["uid"] != uid or room["split"] != split:
                    raise ValueError("Phase 0 manifest index mismatch: " + uid)
                obs, cache = _observations(case["views"], root, contract)
                caches[cache] += 1
                data = _inputs(case["views"], obs)
                truth = case["truth"]
                data.update(_targets(room, case["view_ids"], data["centers"], data["rays"], group in stats))
                data.update(polygon=np.asarray(truth["polygon"], dtype=np.float64),
                            height_m=np.float64(truth["height_m"] if truth["height_m"] is not None else np.nan),
                            regions_json=json.dumps(truth["subregions"], separators=(",", ":")))
                for field in ("known_case", "known_house", "primary_unseen", "historic_test"):
                    data[field] = case["subgroup"][field]
                if group in stats:
                    labels = data["continuation"]
                    stats[group].update(positive=int((labels == 1).sum()), negative=int((labels == 0).sum()),
                                        unknown=int((labels < 0).sum()), valid=int(data["valid"].sum()),
                                        weak=int(data["weak"].sum()), positive_rooms=int((labels == 1).any()))
                path = root / "rooms" / (uid + ".npz")
                _atomic_npz(path, data)
                fingerprint.update(uid.encode())
                fingerprint.update(observe.digest(path).encode())
                manifest[group].append(uid)
                if split == "test":
                    manifest["test"].append(uid)
                if sum(caches.values()) % 250 == 0:
                    print("Prepared", sum(caches.values()), "rooms", flush=True)
            print(split, len(manifest[split]), "target", len(manifest["target_" + split]), flush=True)
    counts = {k: (len(v), len({uid.split("/")[0] for uid in v})) for k, v in manifest.items()}
    if counts != EXPECTED:
        raise ValueError(f"Unexpected frozen room/house counts: {counts}")
    audit = dict(counts=counts, labels=stats, caches=caches, inputs=inputs,
                 fingerprint=fingerprint.hexdigest())
    observe.save(root / "data_audit.json", audit)
    observe.save(root / "manifest.json", manifest)
    print(json.dumps(audit, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    prepare(parser.parse_args().root)
