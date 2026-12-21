"""Prediction-only graph of neighbouring finite walls and observed openings.

Coordinates stay in the metric world frame for the solver. The learnable inputs
contain local lengths, relative angles, pooled RGB features and observation
statistics only. Room names and observation IDs only index outputs and reviews.
"""

from collections import defaultdict

import numpy as np
import torch
from shapely.geometry import LineString, Polygon

from portallayout.models.cross_scene_matcher import opening_probabilities_to_intervals

DIMS = dict(
    room_features=8,
    wall_features=15,
    portal_features=72,
    room_pair_features=5,
    wall_pair_features=7,
    portal_pair_features=7,
)


def ring(points):
    """Canonical CCW exterior without the repeated closing point."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        return None
    p = p[np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1) > 1e-7]
    if len(p) < 3:
        return None
    poly = Polygon(p)
    if not poly.is_valid or poly.area < 1e-6:
        return None
    return p if poly.exterior.is_ccw else p[::-1].copy()


def frame(p):
    edges = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edges, axis=1)
    tangent = edges / lengths[:, None]
    normal = tangent[:, ::-1] * [1.0, -1.0]
    return tangent, normal, lengths


def _corners(p):
    """Merge straight runs before assigning independently movable wall lines."""
    # Compute the turn in the precision used by the solver. A collinear
    # subdivision is not a new wall and has no unique line intersection.
    while len(p) >= 3:
        edges = (np.roll(p, -1, axis=0).astype("f4") - p.astype("f4")).astype(float)
        prev = np.roll(edges, 1, axis=0)
        det = prev[:, 0] * edges[:, 1] - prev[:, 1] * edges[:, 0]
        dot = (prev * edges).sum(1)
        straight = (dot > 0) & (abs(det) <= 1e-6 * dot)
        if not straight.any():
            return None if (abs(det) <= 1e-6 * abs(dot)).any() else p
        p = p[~straight]
    return None


def facing(a, ta, la, b, tb, lb):
    """Signed gap at midpoint of overlap, in the bisector frame of two walls."""
    u = ta - tb
    u /= np.linalg.norm(u)
    n = u[::-1] * [1.0, -1.0]
    ar = la * (ta @ u)
    br = (b - a) @ u
    bl = br + lb * (tb @ u)
    lo, hi = max(0.0, bl), min(ar, br)
    m = (lo + hi) / 2.0
    x = a + (m / (ta @ u)) * ta
    y = b + ((m - br) / (tb @ u)) * tb
    return (y - x) @ n, hi - lo, x, y


def obstructed(a, b, polygons, i, j):
    """A third room must intersect the interior of the connector to occlude it."""
    if np.linalg.norm(a - b) < 1e-7:
        return False
    segment = LineString([a, b])
    return any(
        k != i and k != j and poly is not None and segment.relate_pattern(poly, "T********")
        for k, poly in enumerate(polygons)
    )


def _hits(xy, t, normal, length, center, rays):
    # Keep the closest finite forward segment even for concave polygons.
    den = rays @ normal.T
    distances = np.full_like(den, np.inf)
    offsets = np.einsum("ij,ij->i", xy - center, normal)
    np.divide(offsets, den, out=distances, where=den > 1e-7)
    local = np.einsum("ij,ij->i", center - xy, t)
    along = local + np.where(np.isfinite(distances), distances, 0.0) * (rays @ t.T)
    distances[(distances <= 0) | (along < -1e-6) | (along > length + 1e-6)] = np.inf
    host = distances.argmin(axis=1)
    depth = distances[np.arange(len(rays)), host]
    host[~np.isfinite(depth)] = -1
    return host, depth


def _observe(p, records, first, raw, candidates):
    t, n, length = frame(p)
    support = np.zeros((len(p), 9))
    for view in records:
        oid = view["observation_id"]
        if oid in raw:
            raise ValueError("Repeat observation_id in floor graph")
        center = np.asarray(view["center"], float)
        rays = np.asarray(view["rays"], float)
        prob = np.asarray(view["prob"], np.float32)
        near, far = np.asarray(view["near"], float), np.asarray(view["far"], float)
        visual = np.asarray(view["visual"], np.float32)
        entropy = np.asarray(view.get("entropy", np.zeros_like(prob)), float)
        host, depth = _hits(p, t, n, length, center, rays)
        valid = host >= 0
        ids = host[valid]
        projection = np.einsum("ij,ij->i", rays[valid], n[ids])
        features = np.column_stack(
            (
                np.ones(len(ids)),
                depth[valid],
                projection,
                prob[valid],
                np.abs(depth[valid] - near[valid]),
                np.abs(depth[valid] - far[valid]),
                far[valid] - near[valid],
                entropy[valid],
            )
        )
        np.add.at(support[:, :8], ids, features)
        support[np.unique(ids), 8] += 1
        intervals = opening_probabilities_to_intervals(torch.as_tensor(prob), 0.47, 2, 12)
        raw[oid] = intervals
        for start, end in intervals:
            size = (end - start) % len(prob) + 1
            if size >= len(prob) // 2:
                continue
            idx = (start + np.arange(size)) % len(prob)
            w = host[start]
            if w < 0 or not np.all(host[idx] == w):
                continue
            sel = [start, end]
            endpoints = center + rays[sel] * depth[sel, None]
            bounds = np.sort((endpoints - p[w]) @ t[w])
            width = bounds[1] - bounds[0]
            if width < 1e-5:
                continue
            # Both rims are pooled symmetrically so reversing a wall does not
            # swap the semantics of the two feature blocks.
            border = (np.array([start, end])[:, None] + np.arange(-1, 2)).ravel() % len(prob)
            score = float(prob[idx].mean())
            f = np.r_[
                score,
                prob[idx].max(),
                width,
                near[idx].mean(),
                (far[idx] - near[idx]).mean(),
                (rays[idx] @ n[w]).mean(),
                size / len(prob),
                1.0,
                visual[idx].mean(0),
                visual[border].mean(0),
            ]
            candidates[first + w].append(
                dict(
                    origin=center,
                    rays=rays[sel],
                    center=endpoints.mean(0),
                    bounds=bounds,
                    features=f,
                    meta=dict(observation_id=oid, start=start, end=end, confidence=score),
                )
            )
    support[:, 1:8] /= np.maximum(1, support[:, :1])
    support[:, 0] /= max(1, len(records)) * 256
    support[:, 8] /= max(1, len(records))
    turns = (np.roll(t, 1, axis=0) * n).sum(1)
    geometry = np.column_stack(
        (
            length,
            np.roll(length, 1),
            np.roll(length, -1),
            turns,
            np.roll(turns, -1),
            np.full(len(p), np.log1p(len(records))),
        )
    )
    return np.hstack((geometry, support))


def _cluster(candidates):
    """One actual observation supplies both rays. Never average camera poses."""
    portals, by_wall = [], defaultdict(list)
    for w, proposals in candidates.items():
        for c in sorted(proposals, key=lambda x: -x["meta"]["confidence"]):
            lo, hi = c["bounds"]
            for k in by_wall[w]:
                base = portals[k]
                l, h = base["bounds"]
                iou = (min(hi, h) - max(lo, l)) / (max(hi, h) - min(lo, l))
                if iou >= 0.5:
                    base["members"].append(c["meta"])
                    base["features"][7] += 1
                    break
            else:
                by_wall[w].append(len(portals))
                portals.append(dict(c, wall=w, members=[c["meta"]]))
    return portals, by_wall


def _float(rows, width):
    return torch.from_numpy(np.asarray(rows, np.float32).reshape(-1, width))


def _pairs(rows):
    return torch.as_tensor(rows, dtype=torch.long).reshape(-1, 2)


def build_graph(rooms, views, include_singles=False):
    """Build one floor graph. Edges are stored once with lower room index first."""
    keys, polygons, points, singles, centers, camera_room = [], [], [], [], [], []
    next_ids, prev_ids, room_ids = [], [], []
    raw, candidates = {}, defaultdict(list)
    features = {k: [] for k in DIMS}
    for key, pred in rooms.items():
        single = bool(pred.get("single", False))
        if pred["status"] != "ok" or (single and not include_singles):
            continue
        xy = ring(pred["xy"])
        if xy is not None and not single:
            xy = _corners(xy)
        if xy is None:
            continue
        records = views.get(key, [])
        first, i = len(room_ids), len(keys)
        ids = np.arange(len(xy)) + first
        keys.append(key)
        singles.append(single)
        points.append(xy)
        polygons.append(Polygon(xy))
        next_ids.extend(np.roll(ids, -1))
        prev_ids.extend(np.roll(ids, 1))
        room_ids.extend([i] * len(xy))
        centers.extend(v["center"] for v in records)
        camera_room.extend([i] * len(records))
        wall_f = _observe(xy, records, first, raw, candidates)
        features["wall_features"].extend(wall_f)
        t, _, length = frame(xy)
        area, perimeter = polygons[i].area, length.sum()
        axis_strength = abs(length @ (t[:, 0] + 1j * t[:, 1]) ** 4) / perimeter
        features["room_features"].append(
            [
                np.log1p(len(records)),
                single,
                np.log1p(area),
                np.log1p(perimeter),
                4 * np.pi * area / perimeter**2,
                np.log1p(len(xy)),
                axis_strength,
                wall_f[:, 9].mean(),
            ]
        )

    portals, by_wall = _cluster(candidates)
    features["portal_features"] = [p["features"] for p in portals]
    wall_pairs, room_pairs, portal_pairs, hosts = [], [], [], []
    frames = [frame(p) for p in points]
    base = np.cumsum([0] + list(map(len, points)))
    bounds = [np.array(p.bounds).reshape(2, 2) for p in polygons]
    for i, a in enumerate(polygons):
        for j in range(i + 1, len(keys)):
            sep = np.maximum(bounds[i][0] - bounds[j][1], bounds[j][0] - bounds[i][1])
            if np.linalg.norm(np.maximum(sep, 0.0)) > 1.0:
                continue
            b = polygons[j]
            room_pairs.append([i, j])
            overlap = a.intersection(b).area
            features["room_pair_features"].append(
                [
                    overlap / (a.area + b.area - overlap),
                    overlap,
                    overlap / a.area,
                    overlap / b.area,
                    a.distance(b),
                ]
            )
            ta, na, la = frames[i]
            tb, nb, lb = frames[j]
            alignment = -(na @ nb.T)
            for u, v in np.argwhere(alignment >= np.cos(np.deg2rad(15))):
                gap, span, x, y = facing(points[i][u], ta[u], la[u], points[j][v], tb[v], lb[v])
                if span < 0.30 or abs(gap) > 1.0 or obstructed(x, y, polygons, i, j):
                    continue
                wa, wb = int(base[i] + u), int(base[j] + v)
                wall_pairs.append([wa, wb])
                features["wall_pair_features"].append(
                    [gap, span, alignment[u, v], span / la[u], span / lb[v], la[u], lb[v]]
                )
                for l in by_wall.get(wa, ()):
                    for r in by_wall.get(wb, ()):
                        pa, pb = portals[l], portals[r]
                        delta = pa["center"] - pb["center"]
                        dist = np.linalg.norm(delta)
                        if dist > 1.5:
                            continue
                        fa, fb = pa["features"], pb["features"]
                        va, vb = fa[8:], fb[8:]
                        cosine = va @ vb / max(1e-8, np.linalg.norm(va) * np.linalg.norm(vb))
                        portal_pairs.append([l, r])
                        hosts.append(len(wall_pairs) - 1)
                        features["portal_pair_features"].append(
                            [
                                dist,
                                abs(delta @ ta[u]),
                                abs(fa[2] - fb[2]),
                                abs(gap),
                                min(fa[0], fb[0]),
                                cosine,
                                span,
                            ]
                        )
    graph = {name: _float(rows, DIMS[name]) for name, rows in features.items()}
    graph.update(
        xy=_float([v for p in points for v in p], 2),
        centers=_float(centers, 2),
        single=torch.tensor(singles, dtype=torch.bool),
        wall_pairs=_pairs(wall_pairs),
        room_pairs=_pairs(room_pairs),
        portal_pairs=_pairs(portal_pairs),
        origins=_float([p["origin"] for p in portals], 2),
        rays=_float([p["rays"] for p in portals], 4).reshape(-1, 2, 2),
        keys=keys,
        portal_meta=[dict(p["meta"], members=p["members"]) for p in portals],
        raw_intervals=raw,
    )
    for name, values in dict(
        next=next_ids,
        prev=prev_ids,
        room=room_ids,
        camera_room=camera_room,
        portals=[p["wall"] for p in portals],
        portal_group=list(range(len(portals))),
        portal_wall_pair=hosts,
    ).items():
        graph[name] = torch.tensor(values, dtype=torch.long)
    return graph
