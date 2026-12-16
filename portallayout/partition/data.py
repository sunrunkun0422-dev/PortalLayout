"""Room splits, pose-only BEV frames and separate partition supervision.

All coordinates are native ZInD XY in metres. Array row increases with y.
The historical four-camera sample is a view budget, never a label filter.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from portallayout.continuation.inputs import dataset, groups


SIZE = 256


@lru_cache(maxsize=1)
def _index(directory):
    result = {}
    with (directory / "room_index.jsonl").open() as stream:
        for ref in map(json.loads, stream):
            uid = ref["uid"]
            if uid in result:
                raise ValueError("Duplicate indexed room " + uid)
            result[uid] = ref
    return result


def _read(uids):
    index = _index(dataset.MANIFEST)
    with (dataset.MANIFEST / "all_rooms.jsonl").open("rb") as stream:
        for uid in uids:
            ref = index[uid]
            stream.seek(ref["offset"])
            room = json.loads(stream.read(ref["length"]))
            if (room["uid"] != uid or room["split"] != ref["split"]
                    or room["house_id"] != uid.split("/")[0]):
                raise ValueError("Stale room index for " + uid)
            yield uid, room


def rooms(uids):
    """Load the requested Phase 0 records, preserving their supplied order."""
    return dict(_read(uids))


def _households(uids):
    return {uid.split("/")[0] for uid in uids}


def _check_manifest(result):
    # These counts describe a particular frozen experiment, not eligibility rules.
    expected = {
        "source_train": (279, 237), "aux_train": (155, 142),
        "selection": (16, 16), "calibration": (18, 14),
        "target_train": (183, 161), "target_val": (19, 18),
        "source_test": (40, 34), "target_test": (18, 17),
        "complex_test": (268, 138), "simple_test": (94, 51), "test": (362, 139),
    }
    for name, counts in expected.items():
        uids = result[name]
        if len(uids) != len(set(uids)) or (len(uids), len(_households(uids))) != counts:
            raise ValueError("Frozen partition population changed for " + name)
    # Auxiliary and main supervised rooms in a house belong to the same fold.
    seen = set()
    for uids in (result["source_train"] + result["aux_train"], result["target_train"],
                 result["selection"], result["calibration"], result["target_val"], result["test"]):
        homes = _households(uids)
        if homes & seen:
            raise ValueError("Household leakage across experiment stages")
        seen.update(homes)
    # Evaluation strata can share households. They must never be pooled as
    # independent draws. For example, four source_test rooms are simple.
    if (set(result["source_test"]) & set(result["target_test"])
            or not set(result["source_test"]) <= set(result["test"])
            or not set(result["target_test"]) <= set(result["complex_test"])
            or set(result["complex_test"] + result["simple_test"]) != set(result["test"])):
        raise ValueError("Inconsistent evaluation strata")


def build_manifest():
    """Intersect reliable two-part labels with the historical household split."""
    frozen = groups()
    result = {name: list(frozen[name]) for name in
              ("target_train", "target_val", "target_test", "hidden_test", "simple_test", "test")}
    simple = set(result["simple_test"])
    result["complex_test"] = [uid for uid in frozen["test"] if uid not in simple]
    result["aux_train"] = []
    for name, output in (("train", "source_train"), ("selection", "selection"),
                         ("calibration", "calibration"), ("test", "source_test")):
        result[output] = []
        for uid, room in _read(frozen[name]):
            if len(room["partial_room_ids"]) != 2:
                continue
            flags = room["eligibility_flags"]
            if flags["S7"]:
                result[output].append(uid)
            elif name == "train" and flags["S1"] and room["xy_unit"] == "m":
                # Valid boundary with zero/one usable station on one side.
                # These teach masks and assignment, not two-view refusion.
                result["aux_train"].append(uid)
    for uid, room in _read(result["target_train"] + result["target_val"] + result["target_test"]):
        if (room["raw_wdo_counts"].get("openings", 0) or len(room["partial_room_ids"]) != 1
                or not room["geometry"]["complex"]):
            raise ValueError("Unexpected annotation in target population " + uid)
    _check_manifest(result)
    return result


def frame(centers, rays, near, far, depth):
    """Square from public predictions and camera centres, 10% margin per side."""
    points = [centers]
    for distances in (near, far, depth):
        points.append((centers[:, None] + rays * distances[..., None]).reshape(-1, 2))
    xy = np.concatenate(points)
    lo, hi = xy.min(0), xy.max(0)
    span = np.float32((hi - lo).max() * 1.2)
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Degenerate prediction frame")
    return ((lo + hi - span) * .5).astype(np.float32), span


def _mask(ring, origin, span):
    """Even-odd scan conversion at cell centres. Never extend a finite cut."""
    vertices = np.asarray(ring, np.float64)
    if (vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3
            or not np.isfinite(vertices).all()):
        raise ValueError("Invalid target polygon")
    vertices = (vertices - origin) * (SIZE / float(span))
    a, b = vertices, np.roll(vertices, -1, axis=0)
    # Count intersections with each scanline using the lower endpoint only.
    samples = np.arange(SIZE) + .5
    rows, edges = np.nonzero((a[:, 1] > samples[:, None]) != (b[:, 1] > samples[:, None]))
    d = b[edges] - a[edges]
    x = a[edges, 0] + d[:, 0] * (samples[rows] - a[edges, 1]) / d[:, 1]
    events = np.zeros((SIZE, SIZE + 1), np.uint8)
    np.bitwise_xor.at(events, (rows, np.searchsorted(samples, x)), 1)
    return np.bitwise_xor.accumulate(events[:, :-1], axis=1).astype(np.float32)


def targets(room, view_ids, origin, span, supervised=True):
    """Strong: two masks + finite boundary + assignments. Weak: outer ring only.

    For inference supply room=None, supervised=None. Placeholder values are
    distinguished by the supervision flags and never indicate negative labels.
    """
    result = dict(region=np.zeros((2, SIZE, SIZE), np.float32),
                  union=np.zeros((SIZE, SIZE), np.float32),
                  endpoints=np.zeros((2, 2), np.float32),
                  membership=np.full(len(view_ids), -1, np.int64),
                  supervised=np.bool_(supervised is True))
    if supervised is None:
        return result
    result["union"] = _mask(room["room_polygon"], origin, span)
    if not supervised:
        return result
    graph = room["graph"]
    cuts = [c for c in graph["cuts"] if c["valid"] and len(c["edge_ids"]) == 1]
    if (len(room["partial_room_ids"]) != 2 or len(cuts) != 1
            or sorted(map(len, cuts[0]["sides"])) != [1, 1]):
        raise ValueError("Strong supervision requires one valid two-region cut")
    cut = cuts[0]
    labels = [side[0] for side in cut["sides"]]
    if set(labels) != set(room["partial_room_ids"]):
        raise ValueError("Inconsistent region IDs")
    # Keep the native first side of this paired opening for comparability with
    # the four-view benchmark. The two endpoints have no preferred order.
    side = graph["pairs"][cut["edge_ids"][0]][0]
    xy = np.asarray(graph["side_openings"][side]["xy"], np.float32)
    if xy.shape != (2, 2) or not np.isfinite(xy).all() or np.array_equal(*xy):
        raise ValueError("Invalid opening segment")
    result["endpoints"] = xy
    for i, label in enumerate(labels):
        result["region"][i] = _mask(room["region_polygons"][label], origin, span)
    by_region = {label: i for i, label in enumerate(labels)}
    result["membership"] = np.asarray(
        [by_region.get(room["panos"][pid].get("region"), -1) for pid in view_ids],
        dtype=np.int64)
    return result


_STATION_FIELDS = ("features", "centers", "rays", "near", "far", "opening", "depth",
                   "membership", "valid")


class PartitionDataset(torch.utils.data.Dataset):
    """Read a public cache. Supervision is joined only after the frame is fixed."""

    def __init__(self, root, uids, supervised, mode="all", seed=123):
        if mode not in ("all", "four"):
            raise ValueError("Expected all or four camera mode")
        if supervised is not None and type(supervised) is not bool:
            raise TypeError("supervised must be True, False or None")
        self.root, self.mode, self.seed = Path(root), mode, seed
        self.uids, self.supervised = list(uids), supervised
        self.labels = {} if supervised is None else rooms(self.uids)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, index):
        uid = self.uids[index]
        path = self.root / self.mode / (uid + ".npz")
        with np.load(path, allow_pickle=False) as cache:
            ids = cache["view_ids"].tolist()
            depth_key = "depth_%d" % self.seed
            if self.seed == 123 and depth_key not in cache.files:
                depth_key = "depth"
            # Explicit allowlist: no annotation arrays passed through from disk.
            item = {name: np.asarray(cache[key], dtype=np.float32) for name, key in (
                ("centers", "centers"), ("rays", "rays"), ("near", "near"), ("far", "far"),
                ("opening", "prob"), ("depth", depth_key))}
            item["features"] = np.asarray(cache["features"], np.float16)
        count = len(ids)
        if (count < 2 or len(set(ids)) != count or (self.mode == "four" and count != 4)
                or item["centers"].shape != (count, 2)
                or item["rays"].shape != (count, 256, 2)
                or item["features"].shape != (count, 256, 128)
                or any(item[k].shape != (count, 256) for k in ("near", "far", "opening", "depth"))
                or not all(np.isfinite(value).all() for value in item.values())):
            raise ValueError("Malformed observations for " + uid)
        origin, span = frame(item["centers"], item["rays"], item["near"], item["far"], item["depth"])
        item.update(uid=uid, view_ids=ids, valid=np.ones(count, bool), origin=origin, span=span)
        item.update(targets(self.labels.get(uid), ids, origin, span, self.supervised))
        return item


def collate(items):
    """Pad stations independently of their labels. Padding is never a camera."""
    if not items:
        raise ValueError("Empty partition batch")
    width = max(len(item["valid"]) for item in items)
    batch = {key: [item[key] for item in items] for key in ("uid", "view_ids")}
    for key in _STATION_FIELDS:
        sample = items[0][key]
        tensor = np.full((len(items), width) + sample.shape[1:],
                         -1 if key == "membership" else 0, dtype=sample.dtype)
        for i, item in enumerate(items):
            tensor[i, :len(item["valid"])] = item[key]
        batch[key] = torch.from_numpy(tensor)
    for key in ("origin", "span", "region", "union", "endpoints", "supervised"):
        batch[key] = torch.from_numpy(np.stack([item[key] for item in items]))
    return batch
