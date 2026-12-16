"""Read back a PortalLayout release. Recheck split, coverage and paired inputs."""
from __future__ import annotations

import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

from shapely.geometry import Polygon

from portallayout.datasets.layout_floors import EPS_M, MODES, SPLITS, require, select, summarize
from portallayout.datasets.zind_floor_builder import chosen_houses, sha256
from portallayout.datasets.zind_floor_dataset import read_json, read_jsonl, validate_public_manifest


def rows(root, name):
    with (root / "index" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def key(row):
    return row["split"], row["house"], row["floor"]


def verify(root):
    root = Path(root).resolve()
    contract = read_json(root / "contract.json")
    raw = (root / contract["raw_root"]).resolve()
    split_houses = read_json(root / "splits/official.json")
    houses, lookup = chosen_houses(split_houses, SPLITS)
    require([(v["house"], v["split"]) for v in rows(root, "houses")] ==
            [(h, lookup[h]) for h in houses], "House index mismatch")
    obs, rooms = defaultdict(dict), defaultdict(dict)
    hashes, ids = set(), set()
    for v in rows(root, "observations"):
        oid = v["observation_id"]
        require(oid not in ids and v["sha256"] not in hashes, "Repeat observation or RGB: " + oid)
        ids.add(oid)
        hashes.add(v["sha256"])
        link = root / v["rgb_path"]
        require(link.is_symlink() and link.resolve(strict=True) == raw / v["source"]
                and link.name == oid + ".jpg", "Broken or mismatched link: " + str(link))
        obs[key(v)][oid] = v
    for r in rows(root, "rooms"):
        require(r["room"] not in rooms[key(r)], "Duplicate room")
        rooms[key(r)][r["room"]] = r
    samples = {}
    for mode in MODES:
        full = list(read_jsonl(root / "samples" / (mode + ".jsonl")))
        for split in SPLITS:
            listing = list(read_jsonl(root / "splits" / split / (mode + ".jsonl")))
            require(listing == [r for r in full if r["official_split"] == split], "Split differs: " + mode)
        for s in full:
            k = (s["official_split"], s["house_id"], s["floor_id"])
            require((k, mode) not in samples, "Duplicate sample: " + str(k))
            samples[k, mode] = s
    groups = defaultdict(list)
    stamp = hashlib.sha256()

    def read(path):
        stamp.update(sha256(path).encode())
        return read_json(path)

    for f in rows(root, "floors"):
        k = key(f)
        split, house, _ = k
        floor = "/".join(k)
        require(lookup[house] == split, floor)
        images, expected = obs.pop(k), rooms.pop(k)
        truth = read(root / "labels" / (floor + ".json"))
        polys = truth["layout_complete"]
        require(truth["floor_uid"] == f["floor_uid"] and set(expected) == set(polys), floor)
        for vertices in polys.values():
            poly = Polygon(vertices)
            require(poly.is_valid and poly.area > 0, "Bad GT: " + floor)

        def inputs(mode):
            index = samples.pop((k, mode))
            obj = read(root / index["input_manifest"])
            require(index["floor_uid"] == obj["floor_uid"] == f["floor_uid"] and
                    index["observation_count"] == len(obj["observations"]), floor)
            if mode == "all_panoramas":
                validate_public_manifest(obj)
            else:
                require(obj["meters_per_unit"] == truth["meters_per_unit"] and
                        set(obj) == {"floor_uid", "meters_per_unit", "frame", "selection", "observations"},
                        "Unexpected known-pose fields: " + floor)
            return obj["observations"]

        public = inputs("all_panoramas")
        require([v["observation_id"] for v in public] == sorted(images), floor)
        for v in public:
            path = v["rgb"]["relative_path"]
            require(path == images[v["observation_id"]]["rgb_path"] and "room" not in path, floor)
        posed = {i for i, v in images.items() if v["posed"] == "1"}
        views = inputs("known_all") if posed else []
        by_id = {v["observation_id"]: v for v in views}
        require(len(views) == len(posed) and set(by_id) == posed, floor)
        for i, v in by_id.items():
            require(set(v) == {"observation_id", "room", "rgb_path", "center", "rotation", "camera_height_m"}
                    and v["room"] == images[i]["room"] and v["rgb_path"] == images[i]["rgb_path"]
                    and images[i]["inside"] == "1" and v["camera_height_m"] > 0
                    and all(math.isfinite(x) for x in v["center"] + [v["rotation"], v["camera_height_m"]]),
                    "Bad camera: " + floor)
        counts = Counter(v["room"] for v in images.values())
        valid = Counter(v["room"] for v in views)
        candidates = {name: [] for name in expected}
        for i, v in by_id.items():
            candidates[v["room"]].append(dict(pano=images[i]["pano"], **v))
        centers, draws = select(candidates, seed=contract["seed_per_floor"])
        selected = []
        for name, r in sorted(expected.items()):
            require(int(r["rgb"]) == counts[name] and int(r["posed"]) == valid[name], floor)
            pair = r["draw_ids"].split()
            require(int(r["centers"]) == centers[name] and pair == draws.get(name, []), floor)
            if pair:
                a, b = (by_id[i] for i in pair)
                require(a["room"] == b["room"] == name and math.dist(a["center"], b["center"]) > EPS_M, floor)
                require([images[i]["draw_order"] for i in pair] == ["1", "2"], floor)
                selected.extend([a, b])
        n = len(selected) // 2
        strict = n >= 2 and n == len(polys)
        partial = 2 <= n < len(polys)
        if strict:
            require(inputs("paired_all") == views, "Unpaired full input: " + floor)
        if strict or partial:
            require(inputs("two_per_room" if strict else "two_partial") == selected, "Wrong draw: " + floor)
        row = {name: int(value) if name not in ("split", "house", "floor", "floor_uid") else value
               for name, value in f.items()}
        require((row["rgb"], row["posed"], row["rooms"], row["multi"], row["strict_two"],
                 row["partial_two"], row["metric"]) ==
                (len(images), len(views), len(expected), n, strict, partial, truth["meters_per_unit"] is not None)
                and row["centers"] == sum(centers.values())
                and row["zero"] == sum(c == 0 for c in centers.values())
                and row["single"] == sum(c == 1 for c in centers.values()), "Floor counts: " + floor)
        groups[split].append(row)
    require(not obs and not rooms and not samples, "Orphan input or room")
    require(read_json(root / "summary.json") == {s: summarize(groups[s]) for s in SPLITS}, "Summary mismatch")
    for pattern in ("index/*.csv", "samples/*.jsonl", "splits/official.json", "summary.json", "contract.json"):
        for path in sorted(root.glob(pattern)):
            stamp.update(sha256(path).encode())
    return dict(status="passed", houses=len(houses), floors=sum(map(len, groups.values())),
                unique_rgb_hashes=len(hashes), verified_links=len(ids),
                manifest_digest=stamp.hexdigest())
