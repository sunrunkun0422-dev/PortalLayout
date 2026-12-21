"""Stanford 2D-3D-S panorama index. Only reads the two requested tar subtrees."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import tarfile
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

# Archive sizes and byte locations of the RGB/pose directory headers in the
# seven original uncompressed no_xyz archives. Validate each before seeking.
DIRECTORIES = {
    "area_1": (32684605440, 4487288320, 17606002176),
    "area_2": (51676160000, 20093395968, 19651561472),
    "area_3": (13800714240, 1024, 494412288),
    "area_4": (44488130560, 36944992256, 36897678848),
    "area_5a": (24202209280, 10984980992, 11910553088),
    "area_5b": (40270581760, 134144, 1729144832),
    "area_6": (33672898560, 13218835456, 14437756928),
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def members(path, area, kind):
    prefix = area + "/pano/" + kind
    suffix = "rgb.png" if kind == "rgb" else "pose.json"
    pattern = re.compile(r"camera_([0-9a-f]{32})_(.+)_frame_equirectangular_domain_" + re.escape(suffix))
    size, rgb, pose = DIRECTORIES[area]
    check(path.stat().st_size == size, "Unexpected archive size: " + str(path))
    with path.open("rb") as f:
        f.seek(rgb if kind == "rgb" else pose)
        with tarfile.open(fileobj=f, mode="r:") as archive:
            folder = archive.next()
            check(folder.isdir() and folder.name == prefix, "Missing directory: " + prefix)
            while True:
                item = archive.next()
                if item is None or not item.name.startswith(prefix + "/"):
                    break
                if not item.isfile() or Path(item.name).name.startswith("."):
                    continue
                match = pattern.fullmatch(Path(item.name).name)
                check(match is not None, "Unexpected file: " + item.name)
                with archive.extractfile(item) as data:
                    blob = data.read()
                check(len(blob) == item.size, "Short read: " + item.name)
                yield match.groups(), item, blob


def camera(data, uid):
    obj = json.loads(data)
    rt = np.array(obj["camera_rt_matrix"], dtype=float)
    check(obj["point_uuid"] == uid and rt.shape == (3, 4) and np.isfinite(rt).all(), uid)
    R = rt[:, :3]
    check(np.allclose(R.T @ R, np.eye(3), atol=1e-4) and abs(np.linalg.det(R)-1) < 1e-4, uid)
    center = -R.T @ rt[:, 3]
    error = float(np.linalg.norm(center - np.asarray(obj["camera_location"])))
    check(error < 0.001, "Inconsistent camera position: " + uid)
    return dict(center=center.tolist(), rt=rt.tolist(), center_error_m=error, pose_sha256=sha(data))


def inspect_rgb(data, name):
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        check(image.format == "PNG" and image.size == (4096, 2048) and image.mode in ("RGB", "RGBA"),
              "Unexpected panorama: " + name)
        return dict(sha256=sha(data), size_wh=list(image.size), mode=image.mode)


def scan_area(folder, area, workers=4):
    path = folder / (area + "_no_xyz.tar")
    poses, result, pending = {}, {}, deque()
    for (uid, room), item, data in members(path, area, "pose"):
        check(uid not in poses, "Duplicate pose: " + uid)
        poses[uid] = dict(area=area, room=room, uid=uid, pose_offset=item.offset_data,
                          pose_bytes=item.size, **camera(data, uid))

    def collect():
        uid, future = pending.popleft()
        result[uid].update(future.result())

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (uid, room), item, data in members(path, area, "rgb"):
            check(uid in poses and poses[uid]["room"] == room, "Unpaired RGB: " + item.name)
            result[uid] = dict(**poses.pop(uid), filename=Path(item.name).name, archive=path.name,
                               offset=item.offset_data, length=item.size)
            pending.append((uid, pool.submit(inspect_rgb, data, item.name)))
            if len(pending) >= 2 * workers:
                collect()
        while pending:
            collect()
    check(not poses and result, "Unpaired poses: " + area)
    return [result[i] for i in sorted(result)]


def scan(folder, cache):
    cache.mkdir(exist_ok=True, parents=True)
    for area in DIRECTORIES:
        path = folder / (area + "_no_xyz.tar")
        out = cache / (area + ".json")
        sig = [path.stat().st_size, path.stat().st_mtime_ns]
        if out.is_file():
            entry = json.loads(out.read_text())
            check(entry["archive_stat"] == sig, "Stale scan: " + area)
            rows = entry["rows"]
        else:
            rows = scan_area(folder, area)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(archive_stat=sig, rows=rows), allow_nan=False))
            tmp.replace(out)
        print(area, len(rows), "panoramas,", len({r["room"] for r in rows}), "room names", flush=True)
        yield from rows


def load_rgb(folder, record):
    """Read a single opaque input from the original archive and verify its hash."""
    check(record["archive"] in {a + "_no_xyz.tar" for a in DIRECTORIES}, "Bad archive")
    with (Path(folder) / record["archive"]).open("rb") as stream:
        stream.seek(int(record["offset"]))
        data = stream.read(int(record["length"]))
    check(sha(data) == record["sha256"], "Changed image")
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert("RGB")).copy()


def inside(center, cuboid):
    """MultiViewRoomLayout cuboid convention. Used for a separate GT subset."""
    local = np.asarray(cuboid["R"]) @ np.asarray(center) + cuboid["t"]
    return bool(np.all(np.abs(local) <= np.asarray(cuboid["s"]) / 2))


def stations(group):
    """Same XY tolerance as the ZInD draw. All images stay in the RGB index."""
    unique = []
    for row in sorted(group, key=lambda r: r["uid"]):
        if all(math.dist(row["center"][:2], v["center"][:2]) > 0.0001 for v in unique):
            unique.append(row)
    return unique


def observation(row, posed):
    result = {k: row[k] for k in ("uid", "archive", "offset", "length", "sha256", "size_wh")}
    if posed:
        result.update(room=row["room"], center_xyz_m=row["center"], camera_rt_matrix=row["rt"])
    return result


def screen(rows, boxes, pairs):
    """A local draw by room name and the published cuboid test pairs stay separate."""
    import random

    groups = defaultdict(list)
    for v in rows:
        groups[v["area"], v["room"]].append(v)
    check(set(boxes) == set(pairs) and set(boxes) <= {a + ":" + r for a, r in groups}, "Missing room")
    areas, rooms, photos = [], [], []
    manifests = defaultdict(list)
    for area in sorted({a for a, r in groups}):
        rng = random.Random(1)
        start = len(rooms)
        for a, room in sorted(g for g in groups if g[0] == area):
            key = a + ":" + room
            group = sorted(groups[a, room], key=lambda v: v["uid"])
            pool = stations(group)
            draw = rng.sample(pool, 2) if len(pool) >= 2 else pool
            eligible = key in boxes
            retained = [v for v in group if eligible and inside(v["center"], boxes[key])]
            by_name = {v["filename"]: v for v in retained}
            official = []
            if eligible:
                names = pairs[key]
                check(len(names) == 2 and set(names) <= set(by_name), "Unmatched published pair: " + key)
                official = [by_name[n] for n in names]
                check(len(stations(official)) == 2, "Repeated camera in published pair: " + key)
            sets = {"all_rgb": group, "named_all": group, "named_cap2": draw}
            if len(draw) == 2:
                sets["named_two"] = draw
            if eligible:
                sets.update(cuboid_named_all=group, cuboid_inside_all=retained, official_two=official)
                if len(stations(retained)) > 2:
                    sets.update(multiview_two=official, multiview_all=retained)
            for mode, selected in sets.items():
                manifests[mode, area].extend(observation(v, mode != "all_rgb") for v in selected)
            rooms.append(dict(area=a, room=room, panoramas=len(group), stations=len(pool),
                              cuboid=int(eligible), inside=len(retained) if eligible else "",
                              inside_stations=len(stations(retained)) if eligible else "",
                              named_cap2=" ".join(v["uid"] for v in draw),
                              official_two=" ".join(v["uid"] for v in official)))
            for v in group:
                photos.append(dict(area=a, room=room, uid=v["uid"], filename=v["filename"],
                                   cuboid=int(eligible), inside=int(v in retained) if eligible else "",
                                   cap_order=draw.index(v)+1 if v in draw else "",
                                   official_order=official.index(v)+1 if v in official else "",
                                   archive=v["archive"], offset=v["offset"], length=v["length"],
                                   sha256=v["sha256"]))
        block = rooms[start:]
        areas.append(dict(area=area, spaces=len(block), panoramas=sum(r["panoramas"] for r in block),
                          single=sum(r["stations"] == 1 for r in block),
                          two_plus=sum(r["stations"] >= 2 for r in block),
                          four_plus=sum(r["stations"] >= 4 for r in block),
                          **{mode: len(manifests[mode, area]) for mode in ("named_cap2", "named_two")},
                          cuboids=sum(r["cuboid"] for r in block),
                          three_plus_inside=sum((r["inside_stations"] or 0) >= 3 for r in block),
                          **{mode: len(manifests[mode, area]) for mode in
                             ("cuboid_named_all", "cuboid_inside_all", "official_two",
                              "multiview_two", "multiview_all")}))
        manifests["all_rgb", area].sort(key=lambda v: v["uid"])
    return areas, rooms, photos, manifests


def build(folder, labels, poly_labels, out):
    from collections import Counter
    from portallayout.datasets.layout_floors import table
    from portallayout.datasets.zind_floor_builder import write_json

    files = ("images_test.json", "layouts_test.json", "scenes_test.txt")
    digests = {name: sha((labels / name).read_bytes()) for name in files}
    for name in files:
        check(sha((poly_labels / name).read_bytes()) == digests[name], "Different manifests: " + name)
    boxes = json.loads((labels / "layouts_test.json").read_text())
    listed = (labels / "scenes_test.txt").read_text().splitlines()
    pairs = json.loads((labels / "images_test.json").read_text())
    check(len(boxes) == len(pairs) == len(listed) == 160 and set(listed) == set(boxes), "Split mismatch")
    all_rows = list(scan(folder, out / "audit"))
    check(len(all_rows) == len({v["uid"] for v in all_rows}) == 1413, "Incomplete scan or reused ID")
    areas, rooms, photos, views = screen(all_rows, boxes, {r["scene"]: r["images"] for r in pairs})
    for name, data in (("areas", areas), ("rooms", rooms), ("observations", photos)):
        table(out / "index" / (name + ".csv"), data)
    table(out / "index/multiview_rooms.csv", [r for r in rooms if (r["inside_stations"] or 0) >= 3])
    for (mode, area), observations in views.items():
        write_json(out / mode / (area + ".json"), dict(area=area, mode=mode, observations=observations))
    write_json(out / "labels/cuboids.json", boxes)
    total = {k: sum(r[k] for r in areas) for k in areas[0] if k != "area"}
    report = dict(dataset="Stanford 2D-3D-S", regions=areas, totals=total,
                  all_names_two=[r["area"] for r in areas if r["single"] == 0],
                  cuboid_types=dict(Counter(r["room"].rsplit("_", 1)[0] for r in rooms if r["cuboid"])),
                  cuboid_inside_counts=dict(Counter(r["inside"] for r in rooms if r["cuboid"])),
                  cuboid_unavailable=total["spaces"] - total["cuboids"],
                  shared_names_5a_5b=sorted(set(r["room"] for r in rooms if r["area"] == "area_5a") &
                                            set(r["room"] for r in rooms if r["area"] == "area_5b")),
                  raw_unique_png_hashes=len({v["sha256"] for v in all_rows}),
                  max_pose_center_difference_m=max(v["center_error_m"] for v in all_rows),
                  min_official_xy_baseline_m=min(math.dist(items[i]["center_xyz_m"][:2],
                                                          items[i+1]["center_xyz_m"][:2])
                                                 for (mode, area), items in views.items() if mode == "official_two"
                                                 for i in range(0, len(items), 2)),
                  source_sha256=digests, script_sha256=sha(Path(__file__).read_bytes()),
                  area_is_complete_floor="unverified", cuboid_split="test", inference_run=False)
    write_json(out / "summary.json", report)
    return report
