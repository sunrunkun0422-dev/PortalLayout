"""Offline weak supervision for a fixed graph. Never used to propose relations."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Polygon

from portallayout.datasets.floor_relations import facing, frame, obstructed, ring
from portallayout.datasets.opening_pair_supervision import associate_candidates, pair_cells


def _array(value):
    return value.detach().cpu().numpy()


def _match_walls(pred, target):
    """Closest similarly oriented reference with substantial finite overlap.

    Equal-distance distinct surfaces are ambiguous. A split into collinear
    references may choose the longer of two overlapping pieces.
    """
    t, n, length = frame(pred)
    u, v, size = frame(target)
    angle = n @ v.T
    candidates = defaultdict(list)
    for a, b in np.argwhere(angle >= np.cos(np.deg2rad(15))):
        # Reverse the reference segment to reuse the opposing-wall projection.
        gap, overlap, _, _ = facing(
            pred[a], t[a], length[a], target[b] + size[b] * u[b], -u[b], size[b]
        )
        if overlap >= 0.30 * min(length[a], size[b]) and abs(gap) <= 1.0:
            candidates[a].append((abs(gap), -overlap, b))
    for a, options in candidates.items():
        options.sort()
        error, _, b = options[0]
        if len(options) > 1 and options[1][0] - error < 0.02:
            other = options[1][2]
            if abs((target[other] - target[b]) @ v[b]) > 0.02:
                continue
        yield a, b, error


def _wall_targets(graph, pred, ref, truth, out):
    # Include rooms with no prediction when checking intervening GT geometry.
    # Their annotations do not affect the candidates or learned features.
    extras = [
        ring(t["xy"]) for k, t in truth.items() if k not in graph["keys"] and t.get("xy") is not None
    ]
    polys = [None if p is None else Polygon(p) for p in ref + extras]
    frames = [None if p is None else frame(p) for p in ref]
    base = np.cumsum([0] + list(map(len, pred)))
    matched = {}
    for i, (p, g) in enumerate(zip(pred, ref)):
        if g is None:
            continue
        for local, target, error in _match_walls(p, g):
            w = int(base[i] + local)
            matched[w] = i, target
            out["reliability"][w] = error
    for e, (a, b) in enumerate(graph["wall_pairs"].tolist()):
        if a not in matched or b not in matched:
            continue
        i, u = matched[a]
        j, v = matched[b]
        ta, na, la = frames[i]
        tb, nb, lb = frames[j]
        if -(na[u] @ nb[v]) < np.cos(np.deg2rad(10)):
            out["wall_prob"][e] = 0.0
            continue
        gap, span, x, y = facing(ref[i][u], ta[u], la[u], ref[j][v], tb[v], lb[v])
        common = -0.05 <= gap <= 0.4 and span >= 0.30 and not obstructed(x, y, polys, i, j)
        out["wall_prob"][e] = float(common)
        if common:
            out["thickness"][e] = max(0.0, gap)


def _room_targets(graph, pred, ref, out):
    polygons = [Polygon(p) for p in pred]
    gt = [None if p is None else Polygon(p) for p in ref]
    for e, (i, j) in enumerate(graph["room_pairs"].tolist()):
        if gt[i] is None or gt[j] is None:
            continue
        intersection = polygons[i].intersection(polygons[j])
        excess = intersection.area - gt[i].intersection(gt[j]).area
        out["conflict"][e] = float(excess > 0.10)
        if excess > 0.10:
            # Attribute the correction to the side that occupies more area
            # outside its own reference, strictly within the conflicting patch.
            a = intersection.difference(gt[i]).area
            b = intersection.difference(gt[j]).area
            if a + b > 1e-9:
                out["share"][e] = a / (a + b)


def _records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def _portal_targets(graph, folder, out):
    """Only use non-ambiguous opposite-side links or certified negatives.

    A cluster retains its original observations. Contradictory associations or
    a multi-identity cluster remain unknown. No link alone is not a negative.
    """
    floor = json.loads((folder / "floor_gt.json").read_text())
    negative = {
        frozenset(r["room_uids"]): r["negative_certificate"]
        for r in floor["room_adjacency"]
        if r["label"] == "negative" and r.get("negative_certificate")
    }
    raw = graph["raw_intervals"]
    observations, gt, associations = {}, {}, {}
    for row in _records(folder / "observations_gt.jsonl"):
        oid = row["observation_id"]
        if oid not in raw or not raw[oid]:
            continue
        intervals = [tuple(x) for x in raw[oid]]
        candidates = [dict(candidate_id=i, token_interval_inclusive=x) for i, x in enumerate(intervals)]
        record = dict(
            prediction=dict(openings=candidates), tensor_spec=dict(depth_enclosed=dict(shape=[256]))
        )
        assigned, gt[oid] = associate_candidates(record, row)
        observations[oid] = row["complete_room_uid"]
        for interval, match in zip(intervals, assigned):
            if match["status"] == "associated":
                associations[(oid, *interval)] = match

    entities, ambiguous, links = defaultdict(set), set(), set()
    for link in _records(folder / "portal_links.jsonl"):
        a, b = link["observations"]
        if a not in observations or b not in observations or observations[a] == observations[b]:
            continue
        ia, ib = link["source_interface_a"], link["source_interface_b"]
        if link["ambiguous"]:
            ambiguous.update((ia, ib))
            continue
        if link["side_relation"] != "opposite_side" or link["type"] not in ("door", "opening"):
            continue
        for iid in (ia, ib):
            entities[iid].add(link["physical_interface_uid"])
        links.add(frozenset((ia, ib)))

    groups = []
    for portal in graph["portal_meta"]:
        members, ids = [], set()
        for m in portal["members"]:
            oid = m["observation_id"]
            association = associations.get((oid, m["start"], m["end"]))
            if association is None:
                continue
            iid = association["interface_id"]
            if iid in ambiguous:
                members = []
                break
            ids.update(entities[iid])
            members.append((oid, association))
        groups.append(members if len(ids) <= 1 else [])

    for e, (i, j) in enumerate(graph["portal_pairs"].tolist()):
        votes = set()
        for a, left in groups[i]:
            for b, right in groups[j]:
                if observations[a] == observations[b]:
                    continue
                ia, ib = left["interface_id"], right["interface_id"]
                if frozenset((ia, ib)) in links:
                    votes.add(1)
                    continue
                if entities[ia] & entities[ib]:
                    # An indirect link cannot certify opposite-side observation.
                    continue
                evidence = negative.get(frozenset((observations[a], observations[b])))
                pair = dict(
                    portal_correspondences=[],
                    physical_portal_label="no_shared" if evidence else "unknown",
                    evidence=evidence,
                )
                cells = pair_cells(pair, [left], [right], gt[a], gt[b], floor["metric_scale"])
                if cells[0, 0] == 0:
                    votes.add(0)
        if len(votes) == 1:
            out["portal_prob"][e] = float(votes.pop())


def labels(graph, truth, label_dir=None):
    """Generate CPU targets in graph order. -1 always means no supervision."""
    out = {
        k: torch.full((len(graph[src]),), -1.0, dtype=torch.float32)
        for k, src in [
            ("wall_prob", "wall_pairs"),
            ("thickness", "wall_pairs"),
            ("portal_prob", "portal_pairs"),
            ("conflict", "room_pairs"),
            ("share", "room_pairs"),
            ("reliability", "xy"),
        ]
    }
    ids, xy = _array(graph["room"]), _array(graph["xy"]).astype(float)
    pred = [xy[ids == i] for i in range(len(graph["keys"]))]
    ref = [
        ring(truth[k]["xy"]) if k in truth and truth[k].get("xy") is not None else None
        for k in graph["keys"]
    ]
    _wall_targets(graph, pred, ref, truth, out)
    _room_targets(graph, pred, ref, out)
    if label_dir is not None and len(graph["portal_pairs"]):
        _portal_targets(graph, Path(label_dir), out)
    return out
