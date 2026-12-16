"""Four independently positioned ZInD panoramas per complete room.

Coordinates are unmirrored ZInD floor XY in metres. The stored rotation is the
native ZInD CCW angle in degrees. The older PolyLayout runner negates world X
when importing/exporting its geometry. GT is attached only after RGB selection.
"""
import hashlib
import csv
import json
import math
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data" / "ZInD"
MANIFEST = PROJECT / "experiments/zind_partition_feasibility/outputs/manifests"
GARAGE = "0528/floor_01/complete_room_07"
GARAGE_VIEWS = ("pano_92", "pano_96", "pano_101", "pano_99")


@lru_cache(maxsize=1)
def known_cases():
    """Previously individually displayed rooms and their houses."""
    experiment = PROJECT / "experiments"
    phase0 = MANIFEST.parent / "cases" / "index.md"
    rooms = set(re.findall(r"\[(\d{4}/floor_\d+/complete_room_\d+)\]", phase0.read_text()))
    for house, label in (("0528", "room"), ("0880", "room_id")):
        with (experiment / f"polylayout_{house}_floor01/room_metrics.csv").open() as stream:
            rooms.update(f"{house}/floor_01/{row[label]}" for row in csv.DictReader(stream))
    for case in (experiment / "polylayout_zind_floor_axes/run/test/cases").glob("*/rooms.csv"):
        with case.open() as stream:
            for row in csv.DictReader(stream):
                floor = re.match(r"floor_\d+", row["pano1"]).group()
                rooms.add("/".join((case.parent.name, floor, row["room"])))
    with (experiment / "polylayout_zind_manhattan/run/test/visuals/cases.csv").open() as stream:
        rooms.update("/".join((row["house"], row["floor"], row["room"])) for row in csv.DictReader(stream))
    return frozenset(rooms), frozenset(room.split("/")[0] for room in rooms)


@lru_cache(maxsize=2)
def _annotation(house):
    return json.loads((DATA / house / "zind_data.json").read_text())


def _positive(number):
    return isinstance(number, (float, int)) and math.isfinite(number) and number > 0


def _room_height(room):
    """One flat-ceiling prism only when every available reference agrees."""
    parts = _annotation(room["house_id"])["merger"][room["floor_id"]][room["complete_room_id"]]
    heights = []
    for panos in parts.values():
        for pano in panos.values():
            if not (pano.get("layout_complete") or {}).get("vertices"):
                continue
            scale = (pano.get("floor_plan_transformation") or {}).get("scale")
            ceiling = pano.get("ceiling_height")
            if pano.get("is_ceiling_flat") is not True or not _positive(ceiling) or not _positive(scale):
                return None
            heights.append(ceiling * scale * room["scale_meters_per_coordinate"])
    if heights and max(heights) - min(heights) <= 0.1:
        return sorted(heights)[len(heights) // 2]
    return None


def _views(room):
    scale = room["scale_meters_per_coordinate"]
    selected = []
    if not _positive(scale):
        return selected
    # Opaque camera ID order precedes sampling. Subregion IDs, polygon support,
    # and the Phase 0 GT-assisted 'valid_pano_ids' do not enter eligibility.
    for key, p in sorted(room["panos"].items()):
        xy = p.get("center")
        height = p.get("camera_height")
        trans = p.get("transform") or {}
        if not (p.get("inside") is True and p.get("pose_ok") and p.get("image_status") == "readable"
                and xy and len(xy) == 2 and all(math.isfinite(x) for x in xy)
                and _positive(height) and _positive(trans.get("scale"))
                and isinstance(p.get("rotation"), (float, int)) and math.isfinite(p["rotation"])):
            continue
        path = DATA / room["house_id"] / p["image"]
        if not path.is_file() or any(math.dist(xy, v["center"]) <= 0.0001 for v in selected):
            continue
        selected.append(dict(id=key, pano_id=key, image=p["image"], image_path=str(path),
                             center=xy, camera_height_m=scale * trans["scale"] * height,
                             rotation=p["rotation"], transform=trans, scale_meters_per_coordinate=scale))
    return selected


def _truth(room, views):
    graph = room["graph"]
    camera_regions = [room["panos"][v["id"]]["region"] for v in views]
    cuts = []
    for cut in graph["cuts"]:
        if not cut["valid"] or len(cut["edge_ids"]) != 1:
            continue
        idx = cut["edge_ids"][0]
        side = graph["pairs"][idx][0]
        groups = [[j for j, region in enumerate(camera_regions) if region in ids]
                  for ids in cut["sides"]]
        cuts.append(dict(edge_id=idx, segment=graph["side_openings"][side]["xy"],
                         regions=cut["sides"], groups=groups, two_per_side=all(len(g) == 2 for g in groups)))
    eligible = any(c["two_per_side"] for c in cuts)
    raw_count = room["raw_wdo_counts"].get("openings", 0)
    # Negative is an annotation-conditional impossibility for this four-station
    # sample. Unknown graph connectivity never supplies a physical negative.
    if eligible:
        cut_status = "proxy_positive"
    elif len(set(camera_regions)) < 2 or (len(room["partial_room_ids"]) == 2 and
                                          min(Counter(camera_regions).values()) != 2):
        cut_status = "known_no_2plus2"
    elif graph["connected"] and cuts:
        cut_status = "known_no_2plus2" if not graph["cycle"] and not graph["parallel"] else "unknown"
    else:
        cut_status = "unknown"
    height = _room_height(room)
    return dict(polygon=room["room_polygon"], holes=[], internal_obstacles=room.get("internal", []),
                subregions=room["region_polygons"], camera_regions=camera_regions,
                cut_candidates=cuts, openings=room["opening_endpoints"], raw_opening_count=raw_count,
                floor_m=0.0, ceiling_m=height, height_m=height, cut_status=cut_status,
                physical_opening_visibility="unknown")


def _subgroup(room, truth):
    count = len(room["partial_room_ids"])
    complex_ = (room.get("geometry") or {}).get("complex")
    rooms, houses = known_cases()
    shared = room["manhattan_type"] == "M1"
    primary = count == 2 and complex_ is True and shared
    return dict(complex=complex_ is True, simple=complex_ is False,
                single_region=count == 1, two_regions=count == 2, three_plus_regions=count >= 3,
                eligible_opening=truth["cut_status"] == "proxy_positive",
                no_2plus2=truth["cut_status"] == "known_no_2plus2",
                annotation_unknown=truth["cut_status"] == "unknown",
                shared_axis=shared,
                different_axes=room["manhattan_type"] == "M2",
                primary=primary, primary_unseen=primary and room["house_id"] not in houses,
                known_case=room["uid"] in rooms, known_house=room["house_id"] in houses,
                historic_test=room["split"] == "test")


def iter_cases(split, seed=1, *, uids=None, overrides=None, ledger=None):
    """Yield a single deterministic four-view sample per eligible room.

    A full iteration with ledger=[] records inclusions/exclusions for the entire
    requested split or uid subset. overrides={uid: [id,id,id,id]} is exclusively
    an explicit diagnostic input and is recorded in both case and ledger.
    """
    if split not in ("train", "val", "test"):
        raise ValueError("Expected train, val, or test")
    if isinstance(uids, str):
        uids = [uids]
    requested = None if uids is None else set(uids)
    overrides = overrides or {}
    matched = set()
    with (MANIFEST / "room_index.jsonl").open() as index, (MANIFEST / "all_rooms.jsonl").open("rb") as rooms:
        for line in index:
            ref = json.loads(line)
            uid = ref["uid"]
            if ref["split"] != split or (requested is not None and uid not in requested):
                continue
            matched.add(uid)
            rooms.seek(ref["offset"])
            room = json.loads(rooms.read(ref["length"]))
            if room["uid"] != uid or room["split"] != split:
                raise ValueError("Stale Phase 0 index for " + uid)
            pool = _views(room)
            mode = "explicit_regression" if uid in overrides else "uniform_without_replacement"
            base = dict(uid=uid, house=room["house_id"], split=split, pool_size=len(pool), selection=mode)
            if not _positive(room["scale_meters_per_coordinate"]):
                reason = "missing_metric_scale"
            elif len(pool) < 4:
                reason = "fewer_than_four_usable_centers"
            else:
                reason = "included"
            if reason != "included" and uid in overrides:
                raise ValueError("Override case unavailable: " + uid + " " + reason)
            if reason == "included":
                if uid in overrides:
                    keys = ["pano_" + str(i) if str(i).isdigit() else str(i) for i in overrides[uid]]
                    by_id = {v["id"]: v for v in pool}
                    if len(keys) != 4 or len(set(keys)) != 4 or any(k not in by_id for k in keys):
                        raise ValueError("Override requires four different usable station IDs: " + uid)
                    views = [by_id[k] for k in keys]
                else:
                    salt = hashlib.sha256(f"{seed}/{uid}".encode()).digest()
                    views = random.Random(int.from_bytes(salt, "big")).sample(pool, 4)
                base["view_ids"] = [v["id"] for v in views]
            if ledger is not None:
                ledger.append(dict(base, status=reason))
            if reason != "included":
                continue
            truth = _truth(room, views)
            subgroup = _subgroup(room, truth)
            yield dict(base, floor=room["floor_id"], seed=seed, views=views, truth=truth,
                       subgroup=subgroup, seen=subgroup["known_case"])
    if requested and requested - matched:
        raise ValueError("Unknown case(s) for " + split + ": " + str(sorted(requested - matched)))
