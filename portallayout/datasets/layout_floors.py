"""Build PortalLayout's RGB floor samples and a separate known-pose comparison.

Sources are the house transactions of ZInD-FloorSet-v1. All RGB links have
opaque names because the upstream basenames disclose partial-room membership.
"""
from __future__ import annotations

import csv
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from portallayout.datasets.zind_floor_builder import (
    chosen_houses, native_matrix, public_manifest, sha256, source_observations,
    write_json, write_jsonl,
)
from portallayout.datasets.zind_floor_dataset import read_json, read_jsonl, safe_path
from portallayout.datasets.zind_observable_pairs import finite_positive

SPLITS = ("train", "val", "test")
MODES = ("all_panoramas", "known_all", "paired_all", "two_per_room", "two_partial")
SEED = 1
EPS_M = 0.0001


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pose(raw, scale):
    """Eligibility uses sensor metadata only, never polygon or opening support."""
    if not finite_positive(scale):
        return None, "missing_metric_scale"
    if raw.get("is_inside") is not True:
        return None, "outside_or_unconfirmed"
    matrix = native_matrix(raw)
    if matrix is None or not finite_positive(raw.get("camera_height")):
        return None, "invalid_pose_or_height"
    t = raw["floor_plan_transformation"]
    return dict(center=(matrix[:2, 2] * scale).tolist(), rotation=t["rotation"],
                camera_height_m=raw["camera_height"] * scale * t["scale"]), ""


def select(rooms, seed=SEED):
    """Keep all observations. Only the draw requires distinct station centers."""
    rng = random.Random(seed)
    centers, draws = {}, {}
    for key, group in sorted(rooms.items()):
        stations = []
        for view in sorted(group, key=lambda v: (int(v["pano"].split("_")[-1]), v["observation_id"])):
            if all(math.dist(view["center"], p["center"]) > EPS_M for p in stations):
                stations.append(view)
        centers[key] = len(stations)
        if len(stations) >= 2:
            draws[key] = [v["observation_id"] for v in rng.sample(stations, 2)]
    return centers, draws


def known_manifest(floor_uid, scale, views, draws=None):
    # Keep only the shared known-pose inputs. No raw filenames, subregions or GT walls.
    ids = ([i for room in sorted(draws) for i in draws[room]] if draws is not None
           else sorted(views))
    return dict(floor_uid=floor_uid, meters_per_unit=scale, frame="zind_floor_xy_m_ccw_deg",
                selection="two_per_room" if draws is not None else "all_inside",
                observations=[views[i] for i in ids])


def checked_house(raw_root, store, house, split):
    state = read_json(store / "audit/houses" / (house + ".json"))
    path = safe_path(raw_root, house + "/zind_data.json")
    require(state["house_id"] == house and state["official_split"] == split and
            sha256(path) == state["source_sha256"], "House or annotation changed: " + house)
    ann = read_json(path)
    saved = {r["observation_id"]: r for r in state["observations"]}
    floors = defaultdict(list)
    for src in source_observations(ann, house):
        relative = src["rgb_relative_path"]
        original = safe_path(raw_root, relative)
        stat = original.stat()
        require(state["image_fingerprints"][relative] == [stat.st_size, stat.st_mtime_ns],
                "Image changed since full decode: " + relative)
        cached = saved.pop(src["observation_id"])
        require(cached["rgb_relative_path"] == relative, "Source mismatch: " + relative)
        image = cached["image"]
        require(image["decoded"] and image["aspect_ratio_valid"] and image["mode"] == "RGB"
                and image["sha256"], "Invalid panorama: " + relative)
        src["image"] = image
        floors[src["floor_id"]].append(src)
    require(not saved and set(floors) == set(ann["merger"]) == {f["floor_id"] for f in state["floors"]},
            "Incomplete house: " + house)
    return state, floors


def floor_data(out, raw_root, info, sources, truth, key, indexes):
    """Construct the opaque RGB input first, then the separate oracle inputs and labels."""
    uid = info["floor_uid"]
    folder = "{split}/{house}/{floor}".format(**key)
    scale = truth["metric_scale"]
    images, public, rooms, posed, records = {}, [], defaultdict(list), {}, {}
    for src in sources:
        oid = src["observation_id"]
        room = src["complete_id"]
        raw = src["raw"]
        rgb = "rgb/" + folder + "/" + oid + ".jpg"
        link = out / rgb
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(raw_root / src["rgb_relative_path"], link.parent))
        images[oid] = src["image"]
        public.append(dict(observation_id=oid, rgb_relative_path=rgb))
        camera, reason = pose(raw, scale)
        rooms.setdefault(room, [])
        if camera is not None:
            posed[oid] = dict(observation_id=oid, room=room, rgb_path=rgb, **camera)
            rooms[room].append(dict(pano=src["pano_id"], **posed[oid]))
        records[oid] = dict(**key, room=room, partial=src["partial_id"], pano=src["pano_id"],
                            observation_id=oid, rgb_path=rgb, source=src["rgb_relative_path"],
                            sha256=src["image"]["sha256"], inside=int(raw.get("is_inside") is True),
                            posed=int(camera is not None), exclusion=reason, draw_order="")
    require(len(public) == len(records) == info["annotated_observation_count"], folder)
    manifest = public_manifest(info["sample_id"], uid, public, images)
    write_json(out / "inputs" / (folder + ".json"), manifest)
    centers, draws = select(rooms)
    total = Counter(v["room"] for v in records.values())
    strict = len(draws) == len(rooms) and len(rooms) >= 2
    partial = 2 <= len(draws) < len(rooms)
    for room in sorted(rooms):
        for number, oid in enumerate(draws.get(room, []), 1):
            records[oid]["draw_order"] = number
        indexes["rooms"].append(dict(**key, room=room, rgb=total[room], posed=len(rooms[room]),
                                     centers=centers[room], draw_ids=" ".join(draws.get(room, []))))
    indexes["observations"].extend(records.values())
    meta = dict(**key, floor_uid=uid, rooms=len(rooms), rgb=len(records), posed=len(posed),
                metric=int(scale is not None), centers=sum(centers.values()),
                zero=sum(n == 0 for n in centers.values()), single=sum(n == 1 for n in centers.values()),
                multi=len(draws), strict_two=int(strict), partial_two=int(partial))
    indexes["floors"].append(meta)
    files = {"all_panoramas": ("inputs/" + folder + ".json", len(public))}
    if posed:
        path = "known_pose/all/" + folder + ".json"
        write_json(out / path, known_manifest(uid, scale, posed))
        files["known_all"] = path, len(posed)
        if strict:
            files["paired_all"] = files["known_all"]
    if strict or partial:
        mode = "two_per_room" if strict else "two_partial"
        path = "known_pose/" + mode + "/" + folder + ".json"
        write_json(out / path, known_manifest(uid, scale, posed, draws))
        files[mode] = path, 2 * len(draws)
    for mode, (path, count) in files.items():
        indexes[mode].append(dict(official_split=key["split"], house_id=key["house"], floor_id=key["floor"],
                                  floor_uid=uid, sample_id=info["sample_id"] if mode == "all_panoramas"
                                  else mode + "_" + uid, input_manifest=path, observation_count=count))
    polygons = {}
    for ref in truth["complete_rooms"]:
        members = {records[i]["room"] for i in ref["observation_ids"]}
        require(len(members) == 1 and ref["geometry_consistent"] and ref["polygon_floor_native"],
                "Invalid or ambiguous floor GT: " + folder)
        room = members.pop()
        require(room not in polygons and total[room] == len(ref["observation_ids"]), folder)
        polygons[room] = ref["polygon_floor_native"]
    require(set(polygons) == set(rooms), "Incomplete floor GT: " + folder)
    write_json(out / "labels" / (folder + ".json"), dict(
        floor_uid=uid, unit="zind_floor_coordinate", meters_per_unit=scale,
        layout_complete=polygons, source_label_dir=info["label_dir"]))
    return meta


def summarize(rows):
    def counts(group):
        return dict(houses=len({r["house"] for r in group}), floors=len(group),
                    **{k: sum(r[k] for r in group) for k in
                       ("rooms", "rgb", "posed", "centers", "zero", "single", "multi")})
    metric = [r for r in rows if r["metric"]]
    strict = [r for r in rows if r["strict_two"]]
    partial = [r for r in rows if r["partial_two"]]
    return dict(all_rgb=counts(rows), multiroom=counts([r for r in rows if r["rooms"] >= 2]),
                known_all=counts([r for r in rows if r["posed"]]),
                metric=counts(metric), metric_multiroom=counts([r for r in metric if r["rooms"] >= 2]),
                all_rooms_covered=counts([r for r in metric if r["rooms"] >= 2 and not r["zero"]]),
                strict_two=dict(**counts(strict), selected=2 * sum(r["rooms"] for r in strict)),
                partial_two=dict(**counts(partial), selected=2 * sum(r["multi"] for r in partial)))


def build(out, raw_root, partition, train_store, eval_store):
    out, raw_root = Path(out).resolve(), Path(raw_root).resolve()
    require(not out.exists() and raw_root not in out.parents, "Use a fresh directory outside ZInD: " + str(out))
    split_houses = read_json(partition)
    houses, lookup = chosen_houses(split_houses, SPLITS)
    require(set(split_houses) == set(SPLITS) and
            set(houses) == {p.name for p in raw_root.iterdir() if p.name.isdigit()}, "House inventory mismatch")
    stores = {"train": Path(train_store), "val": Path(eval_store), "test": Path(eval_store)}
    for store in set(stores.values()):
        require(read_json(store / "dataset_meta.json")["status"] == "complete" and
                read_json(store / "splits/official_house_split.json") == split_houses,
                "Unfinished or different FloorSet: " + str(store))
    out.mkdir(parents=True)
    write_json(out / "splits/official.json", split_houses)
    indexes = defaultdict(list)
    for number, house in enumerate(houses, 1):
        split = lookup[house]
        store = stores[split]
        state, sources = checked_house(raw_root, store, house, split)
        rows = []
        for info in state["floors"]:
            label = info["label_dir"] + "/floor_gt.json"
            require(sha256(store / label) == state["output_sha256"][label], "Changed GT: " + label)
            truth = read_json(store / label)
            key = dict(split=split, house=house, floor=info["floor_id"])
            require(truth["floor_uid"] == info["floor_uid"] and truth["house_id"] == house
                    and truth["floor_id"] == key["floor"], "GT mismatch: " + label)
            rows.append(floor_data(out, raw_root, info, sources[key["floor"]], truth, key, indexes))
        indexes["houses"].append(dict(split=split, house=house, floors=len(rows),
                                      rooms=sum(r["rooms"] for r in rows), rgb=sum(r["rgb"] for r in rows),
                                      annotation_sha256=state["source_sha256"]))
        if number % 200 == 0:
            print("Indexed", number, "houses", len(indexes["observations"]), "panoramas", flush=True)
    for name in ("houses", "floors", "rooms", "observations"):
        table(out / "index" / (name + ".csv"), indexes[name])
    for mode in MODES:
        write_jsonl(out / "samples" / (mode + ".jsonl"), indexes[mode])
    for split in SPLITS:
        for mode in MODES:
            write_jsonl(out / "splits" / split / (mode + ".jsonl"),
                        (s for s in indexes[mode] if s["official_split"] == split))
    report = {s: summarize([r for r in indexes["floors"] if r["split"] == s]) for s in SPLITS}
    write_json(out / "summary.json", report)
    write_json(out / "contract.json", dict(
        dataset="PortalLayout-ZInD-v1", partition_sha256=sha256(partition),
        stores={s: dict(path=os.path.relpath(p.resolve(), out), contract=sha256(p / "audit/build_contract.json"))
                for s, p in stores.items()}, raw_root=os.path.relpath(raw_root, out),
        builder_sha256=sha256(__file__), station_tolerance_m=EPS_M, seed_per_floor=SEED,
        historical_test=True, model_inference=False))
    return report


class LayoutFloors:
    """Read one split and input mode. Only explicit supervision() accesses GT."""

    def __init__(self, root, split, mode="all_panoramas"):
        require(split in SPLITS and mode in MODES, "Invalid split or mode")
        self.root = Path(root).resolve()
        self.samples = list(read_jsonl(self.root / "splits" / split / (mode + ".jsonl")))
        self.split = split

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return read_json(safe_path(self.root, self.samples[index]["input_manifest"]))

    def images(self, index, size=None):
        """Yield RGB arrays in manifest order. Optional size is (width, height)."""
        import numpy as np
        from PIL import Image

        for view in self[index]["observations"]:
            name = view["rgb_path"] if "rgb_path" in view else view["rgb"]["relative_path"]
            with Image.open(self.root / name) as im:
                image = im.convert("RGB")
                if size is not None:
                    image = image.resize(size, Image.Resampling.BICUBIC)
                yield np.asarray(image).copy()

    def supervision(self, index):
        row = self.samples[index]
        return read_json(self.root / "labels" / self.split / row["house_id"] / (row["floor_id"] + ".json"))
