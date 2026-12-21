"""Offline-only ZInD opening entry, association and conditional match counts.

Units are (observation, physical proxy) for single-view coverage, and one
physical proxy per floor thereafter. Neither the room group nor the denominator
depends on successful wall fitting. All identities are geometric proxies.
"""

import csv
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from portallayout.datasets.opening_pair_supervision import associate_candidates, circular_iou
from portallayout.evaluation.benchmark_cases import draw_two


_FIELDS = (
    "links",
    "proxy_total",
    "proxy_door",
    "proxy_opening",
    "proxy_available",
    "proxy_missing",
    "side_total",
    "side_available",
    "side_missing",
    "side_detected",
    "side_associated",
    "bilateral",
    "bilateral_unique",
    "candidate",
    "matched",
    "edges",
    "accepted_edges",
    "rejected_edges",
    "candidate_edges",
    "matched_edges",
)
_ID = ("dataset", "group", "draw", "seed", "arm")


@lru_cache(maxsize=4)
def _annotations(folder, version):
    """Cache only the projection fields for repeated seeds on the same floor."""
    observations = {}
    with (folder / "observations_gt.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            observations[record["observation_id"]] = dict(
                layout_validity=record["layout_validity"],
                interfaces_by_layout={"layout_raw": record["interfaces_by_layout"]["layout_raw"]},
            )
    with (folder / "portal_links.jsonl").open() as stream:
        links = [json.loads(line) for line in stream]
    return observations, links


def _detections(record, intervals, wanted):
    """Use one-to-one IoU hits, and separately the stricter usable associations."""
    raw = [tuple(x) for x in intervals]
    openings = [dict(candidate_id=i, token_interval_inclusive=x) for i, x in enumerate(raw)]
    assigned, gt = associate_candidates(
        dict(prediction=dict(openings=openings), tensor_spec=dict(depth_enclosed=dict(shape=[256]))),
        record,
    )
    unique = {
        x["interface_id"]: interval for interval, x in zip(raw, assigned) if x["status"] == "associated"
    }
    valid = {
        k: gt[k]["projection"]
        for k in wanted
        if k in gt and (gt[k].get("projection") or {}).get("length_u", 0.0) > 0
    }
    # Lock unique associations before allowing IoU-only hits. This makes the
    # stricter stage a true subset even for one broad, ambiguous detection.
    hits = set(unique).intersection(valid)
    others = sorted(set(valid) - hits)
    remaining = [x for x in raw if x not in unique.values()]
    if remaining and others:
        iou = np.array(
            [
                [
                    circular_iou(
                        start / 256.0,
                        ((end - start) % 256 + 1) / 256.0,
                        valid[k]["start_u"],
                        valid[k]["length_u"],
                    )
                    for k in others
                ]
                for start, end in remaining
            ]
        )
        a, b = linear_sum_assignment(-np.where(iou >= 0.5, iou + len(raw) + 1, 0.0))
        hits.update(others[j] for i, j in zip(a, b) if iou[i, j] >= 0.5)
    return valid, hits, unique


def counts(graph, pred, case, label_dir):
    """Count distinct proxies with both sides present in the supplied view budget.

    A missing graph observation contributes to the full denominator, never to
    available-only recall. An available observation with no intervals is a miss.
    Bilateral hits must refer to the same directly linked observation pair.
    """
    if case["dataset"] != "zind":
        return dict.fromkeys(_FIELDS)
    folder = Path(label_dir)
    version = tuple(
        (folder / name).stat().st_mtime_ns for name in ("observations_gt.jsonl", "portal_links.jsonl")
    )
    annotation, links = _annotations(folder, version)
    multi = {key for key, rows in draw_two(case["rooms"], 1).items() if len(rows) == 2}
    rooms = {v["observation_id"]: k for k in multi for v in case["rooms"][k]}
    physical, pairs, wanted = {}, defaultdict(set), defaultdict(set)
    ambiguous = set()
    for row in links:
        a, b = row["observations"]
        if a not in rooms or b not in rooms or rooms[a] == rooms[b]:
            continue
        ia, ib = row["source_interface_a"], row["source_interface_b"]
        if row["ambiguous"]:
            ambiguous.update((ia, ib))
            continue
        if row["side_relation"] != "opposite_side" or row["type"] not in ("door", "opening"):
            continue
        uid = row["physical_interface_uid"]
        physical[uid] = row["type"]
        pairs[uid].add(tuple(sorted(((a, ia), (b, ib)))))
        wanted[a].add(ia)
        wanted[b].add(ib)

    available, detected, associated = set(), set(), {}
    for oid, refs in wanted.items():
        an = annotation.get(oid)
        if not an or not an["layout_validity"].get("layout_raw_interface_inventory"):
            continue
        if oid not in graph["raw_intervals"]:
            continue
        valid, hits, unique = _detections(an, graph["raw_intervals"][oid], refs)
        available.update((oid, x) for x in valid)
        detected.update((oid, x) for x in hits)
        associated.update({(oid, x): (oid, *v) for x, v in unique.items() if x not in ambiguous})

    sides, available_sides, seen_sides, usable_sides = set(), set(), set(), set()
    covered, bilateral, both_unique = set(), set(), set()
    owner = defaultdict(set)
    direct = defaultdict(set)
    for uid, links in pairs.items():
        for a, b in links:
            for x in (a, b):
                side = (uid, x[0])
                sides.add(side)
                if x in available:
                    available_sides.add(side)
                if x in detected:
                    seen_sides.add(side)
                if x in associated:
                    usable_sides.add(side)
                    owner[associated[x]].add(uid)
            if a in available and b in available:
                covered.add(uid)
            if a in detected and b in detected:
                bilateral.add(uid)
            if a in associated and b in associated:
                both_unique.add(uid)
                direct[frozenset((associated[a], associated[b]))].add(uid)

    members = []
    for portal in graph["portal_meta"]:
        keys = {(m["observation_id"], m["start"], m["end"]) for m in portal["members"]}
        ids = set().union(*(owner[k] for k in keys))
        members.append(keys if len(ids) == 1 else set())
    probabilities = pred["portal_prob"]
    if hasattr(probabilities, "tolist"):
        probabilities = probabilities.tolist()
    edges = graph["portal_pairs"].tolist()
    if len(probabilities) != len(edges):
        raise ValueError("Opening decisions and edge indices differ")
    candidates, matched = set(), set()
    good = correct = 0
    for (i, j), prob in zip(edges, probabilities):
        ids = set()
        for a in members[i]:
            for b in members[j]:
                ids.update(direct.get(frozenset((a, b)), ()))
        if len(ids) == 1:
            good += 1
            candidates.update(ids)
            if prob > 0:
                matched.update(ids)
                correct += 1
    accepted = sum(x > 0 for x in probabilities)
    return dict(
        links=sum(map(len, pairs.values())),
        proxy_total=len(physical),
        proxy_door=sum(x == "door" for x in physical.values()),
        proxy_opening=sum(x == "opening" for x in physical.values()),
        proxy_available=len(covered),
        proxy_missing=len(physical) - len(covered),
        side_total=len(sides),
        side_available=len(available_sides),
        side_missing=len(sides) - len(available_sides),
        side_detected=len(seen_sides),
        side_associated=len(usable_sides),
        bilateral=len(bilateral),
        bilateral_unique=len(both_unique),
        candidate=len(candidates),
        matched=len(matched),
        edges=len(edges),
        accepted_edges=accepted,
        rejected_edges=len(edges) - accepted,
        candidate_edges=good,
        matched_edges=correct,
    )


def export(rows, out):
    """Write one row per floor, budget draw, seed and arm. Empty rates are N/A."""
    path = Path(out)
    if path.suffix != ".csv":
        path = path / "portal_entry.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rates = dict(
        single_recall=("side_detected", "side_available"),
        bilateral_recall=("bilateral", "proxy_available"),
        candidate_recall=("candidate", "proxy_available"),
        conditional_match=("matched", "candidate"),
        end_to_end_recall=("matched", "proxy_available"),
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=_ID + _FIELDS + tuple(rates))
        writer.writeheader()
        for record in rows:
            writer.writerow(
                dict(
                    record,
                    **{k: record[a] / record[b] if record[b] else None for k, (a, b) in rates.items()},
                )
            )
    return path
