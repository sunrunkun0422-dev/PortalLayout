"""Shared, prediction-only inputs for the fixed known-pose layout study."""
import csv
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ZIND = PROJECT / "data/PortalLayout-ZInD-v1"
STANFORD = PROJECT / "data/PortalLayout-2D3DS-v1"
ARCHIVE = PROJECT / "experiments/stanford_comparison"
PAIRS = PROJECT.parent / "PolyLayout/pixloc/pixlib/datasets/2d3ds/images_test.json"
DEFAULT_ROOT = PROJECT / "experiments/layout_benchmark/run"
SEEDS = ("123", "3407", "2026")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1048576), b""):
            h.update(piece)
    return h.hexdigest()


def signature(obj):
    # Insertion order is part of the solver input, including room order.
    return hashlib.sha256(json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def index(name):
    with (ZIND / "index" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                yield row


def draw_two(rooms, seed):
    """Same ordering and station tolerance as layout_floors.select, retaining singles."""
    rng = random.Random(seed)
    selected = {}
    for key, rows in sorted(rooms.items()):
        stations = []
        for view in rows:
            if all(math.dist(view["center"], v["center"]) > 1e-4 for v in stations):
                stations.append(view)
        selected[key] = rng.sample(stations, 2) if len(stations) >= 2 else stations
    return selected


def case_key(case):
    return "%s/%s/%s" % (case["dataset"], case["group"],
                         "all" if not case["draw"] else "two_%d" % case["draw"])


def make_case(dataset, group, rooms, draw):
    return dict(dataset=dataset, group=group, budget="two" if draw else "all",
                draw=draw, rooms=rooms)


def zind_cases():
    observations = {r["observation_id"]: r for r in index("observations") if r["posed"] == "1"}
    ids = defaultdict(dict)
    for row in index("rooms"):
        ids[row["house"] + "/" + row["floor"]][row["room"]] = row["draw_ids"].split()
    for meta in index("floors"):
        if meta["metric"] != "1" or int(meta["rooms"]) < 2:
            continue
        group = meta["house"] + "/" + meta["floor"]
        src = read(ZIND / "known_pose/all/test" / (group + ".json"))
        check(src["floor_uid"] == meta["floor_uid"] and src["meters_per_unit"] > 0, group)
        rooms = {k: [] for k in sorted(ids[group])}
        for view in src["observations"]:
            v = observations[view["observation_id"]]
            check((v["house"] + "/" + v["floor"], v["room"], v["rgb_path"]) ==
                  (group, view["room"], view["rgb_path"]), "Observation mismatch in " + group)
            rooms[view["room"]].append(dict(view, pano=v["pano"], sha256=v["sha256"]))
        for rows in rooms.values():
            rows.sort(key=lambda v: (int(v["pano"].split("_")[-1]), v["observation_id"]))
        check(len(rooms) == int(meta["rooms"]) and sum(map(len, rooms.values())) ==
              int(meta["posed"]) == int(meta["centers"]), "Unexpected station count " + group)
        first = draw_two(rooms, 1)
        for room, rows in first.items():
            check(([r["observation_id"] for r in rows] if len(rows) == 2 else [])
                  == ids[group][room], "Seed 1 draw drift " + group + "/" + room)
        if group == "0528/floor_01":
            inventory = read(PROJECT / "experiments/polylayout_0528_all55/inventory.json")
            for key, selected in (("draw18", first), ("all55", rooms)):
                check({k: [int(v["pano"].split("_")[-1]) for v in vs] for k, vs in selected.items()}
                      == inventory[key], "Historical 0528 input mismatch")
        yield make_case("zind", group, rooms, 0)
        yield make_case("zind", group, first, 1)
        if all(len(v) >= 2 for v in rooms.values()):
            for seed in range(2, 6):
                yield make_case("zind", group, draw_two(rooms, seed), seed)


def stanford_cases():
    pairs = read(PAIRS)
    check(sha(PAIRS) == read(ARCHIVE / "run/portal/contract.json")["pairs"], "Published pairs changed")
    for path in sorted((STANFORD / "official_two").glob("area_*.json")):
        area = path.stem
        published = {v["uid"]: v for v in read(path)["observations"]}
        full = read(STANFORD / "cuboid_inside_all" / path.name)["observations"]
        order = [r for r in pairs if r["scene"].split(":")[0] == area]
        two = {r["scene"]: [published[n.split("_")[1]] for n in r["images"]] for r in order}
        expanded = {k: list(v) for k, v in two.items()}
        check(len(published) == 2 * len(order) and len({v["uid"] for rows in two.values()
              for v in rows}) == len(published), "Published camera mismatch " + area)
        for v in full:
            key = area + ":" + v["room"]
            if v["uid"] in published:
                check(v in two[key], "Mismatched pose or membership " + key)
            else:
                expanded[key].append(v)
        check(len({v["uid"] for v in full}) == len(full) == sum(map(len, expanded.values())), area)
        yield make_case("stanford", area, two, 1)
        yield make_case("stanford", area, expanded, 0)


def build():
    cases = list(zind_cases()) + list(stanford_cases())
    strict = {c["group"] for c in cases if c["draw"] > 1}
    def priority(c):
        g = c["group"]
        category = (0 if g == "0528/floor_01" else 1 if g == "area_3" else
                    2 if g in strict else 3 if c["dataset"] == "stanford" else 4)
        return (category, c["draw"] > 1, g, c["draw"])
    cases.sort(key=priority)
    totals = {}
    for dataset in ("zind", "stanford"):
        full = [c for c in cases if c["dataset"] == dataset and not c["draw"]]
        two = [c for c in cases if c["dataset"] == dataset and c["draw"] == 1]
        counts = [len(v) for c in full for v in c["rooms"].values()]
        totals[dataset] = dict(groups=len(full), rooms=len(counts), all=sum(counts),
                               two=sum(len(v) for c in two for v in c["rooms"].values()),
                               single=counts.count(1), zero=counts.count(0),
                               expandable=sum(n > 2 for n in counts))
    check(totals == dict(zind=dict(groups=248, rooms=1925, all=5358, two=2762, single=728,
                                  zero=180, expandable=572),
                         stanford=dict(groups=7, rooms=160, all=533, two=320, single=0,
                                       zero=0, expandable=96)) and len(strict) == 14 and
          len(set(map(case_key, cases))) == len(cases) == 566, "Unexpected split " + str(totals))
    archive = read(PROJECT / "experiments/spatial_continuation/runs/frozen/floors/index.json")["eligible"]
    check(len(set(archive)) == 196 and set(archive) <= {c["group"] for c in cases}, "Legacy split changed")
    return cases, dict(schema=1, totals=totals, strict=sorted(strict), legacy=archive,
                       cases={case_key(c): signature(c) for c in cases})


def prepare(root):
    cases, manifest = build()
    path = root / "manifest.json"
    if path.exists():
        check(read(path) == manifest, "Manifest changed. Use a new output directory.")
    for case in cases:
        target = root / "inputs" / (case_key(case) + ".json")
        if not target.exists():
            save(target, case)
        check(signature(read(target)) == signature(case), "Cached input changed " + str(target))
    if not path.exists():
        save(path, manifest)
    return cases, manifest
