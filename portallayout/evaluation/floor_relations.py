"""Offline, metric XY scoring. Only annotations define the inner-wall samples."""

from collections import defaultdict
from functools import lru_cache
import math

import numpy as np
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from portallayout.evaluation.benchmark_geometry import _footprint, _planar


_EPS = 1e-9
_MIN_LENGTH = 0.30
_COS = np.cos(np.deg2rad(10))
_SPACING = 0.05
_MISSING = {"missing", "missing_prediction", "no_view", "no_views", "unobserved"}


def _walls(polygons):
    """Use CCW exterior rings. Merge redundant collinear segments before testing length."""
    rooms, starts, ends = [], [], []
    for room, poly in polygons.items():
        points = np.asarray(orient(poly).exterior.coords)
        edges = np.diff(points, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        use = lengths > _EPS
        tangent = edges[use] / lengths[use, None]
        corners = np.sum(tangent * np.roll(tangent, 1, axis=0), axis=1) < 1 - 1e-12
        points = points[:-1][use][corners]
        rooms.extend([room] * len(points))
        starts.extend(points)
        ends.extend(np.roll(points, -1, axis=0))
    a, b = np.asarray(starts), np.asarray(ends)
    length = np.linalg.norm(b - a, axis=1)
    tangent = (b - a) / length[:, None]
    normal = tangent[:, ::-1] * [1.0, -1.0]
    return np.asarray(rooms), a, b, length, tangent, normal


def _intervals(i, walls):
    """Project finite opposite walls onto wall i and clip by signed perpendicular gap."""
    rooms, a, b, length, tangent, normal = walls
    t, n = tangent[i], normal[i]
    candidates = (rooms != rooms[i]) & (normal @ n <= -_COS + _EPS)
    lo = np.maximum((b - a[i]) @ t, 0.0)
    hi = np.minimum((a - a[i]) @ t, length[i])
    for j in np.flatnonzero(candidates & (hi - lo >= _MIN_LENGTH - _EPS)):
        # The normal gap is linear across the common span, including tilted walls.
        slope = (tangent[j] @ n) / (tangent[j] @ t)
        intercept = (b[j] - a[i]) @ (n - slope * t)
        left, right = lo[j], hi[j]
        if abs(slope) > _EPS:
            u, v = sorted(((-0.05 - intercept) / slope, (0.40 - intercept) / slope))
            left, right = max(left, u), min(right, v)
        elif not -0.05 - _EPS <= intercept <= 0.40 + _EPS:
            continue
        if right - left >= _MIN_LENGTH - _EPS:
            yield j, left, right, slope, intercept


def _unblocked(points, other, blockers):
    """Reject a crossing of a third room, including thin or unobserved rooms."""
    valid = np.ones(len(points), dtype=bool)
    lo, hi = np.minimum(points, other), np.maximum(points, other)
    for poly, (x0, y0, x1, y1) in blockers:
        near = (lo[:, 0] <= x1) & (lo[:, 1] <= y1) & (hi[:, 0] >= x0) & (hi[:, 1] >= y0)
        for k in np.flatnonzero(valid & near):
            p, q = points[k], other[k]
            path = Point(p) if np.array_equal(p, q) else LineString([p, q])
            valid[k] = not poly.intersects(path)
    return valid


@lru_cache(maxsize=320)
def _reference(rings, eligible):
    polygons = {room: _footprint({"xy": xy}) for room, xy in rings}
    polygons = {r: p for r, p in polygons.items() if p is not None}
    if len(eligible.intersection(polygons)) < 2:
        return {}
    walls = _walls(polygons)
    rooms, starts, _, lengths, tangent, normal = walls
    bounds = {r: p.bounds for r, p in polygons.items()}
    ref = defaultdict(list)
    for i, room in enumerate(rooms):
        if room not in eligible or lengths[i] < _MIN_LENGTH - _EPS:
            continue
        spans = list(_intervals(i, walls))
        for j, left, right, slope, intercept in spans:
            if rooms[j] not in eligible:
                continue
            count = math.ceil((right - left - _EPS) / _SPACING)
            s = left + (np.arange(count) + 0.5) * ((right - left) / count)
            # Ambiguous portions cannot be assigned to a single opposing wall.
            for k, u, v, _, _ in spans:
                if j != k:
                    s = s[(s < u) | (s > v)]
            if not len(s):
                continue
            points = starts[i] + s[:, None] * tangent[i]
            other = points + (intercept + slope * s)[:, None] * normal[i]
            blockers = ((p, bounds[r]) for r, p in polygons.items() if r != room and r != rooms[j])
            valid = _unblocked(points, other, blockers)
            if valid.any():
                ref[str(room)].append(points[valid])
    result = {r: np.concatenate(parts) for r, parts in ref.items()}
    for points in result.values():
        points.flags.writeable = False
    return result


def inner_reference(truth, multi=None):
    """Return immutable XY samples on each eligible side of an annotated interface.

    The sampling step is at most 5 cm. Only a pair of eligible rooms can supply
    samples, but every annotated room participates in ambiguity and occlusion tests.
    The cache key deliberately excludes predictions, seeds and method names.
    """
    rings = tuple(
        (r, tuple(map(tuple, row["xy"])))
        for r, row in sorted(truth.items())
        if row and row.get("status", "ok") == "ok" and row.get("xy") is not None
    )
    return dict(_reference(rings, frozenset(truth if multi is None else multi)))


def _distance(points, poly):
    """Closest point on a finite edge of this room, including the endpoints."""
    ring = np.asarray(poly.exterior.coords)
    start, delta = ring[:-1], np.diff(ring, axis=0)
    norm2 = (delta**2).sum(axis=1)
    use = norm2 > _EPS**2
    delta = delta[use]
    residual = points[:, None, :] - start[use]
    u = np.einsum("ijk,jk->ij", residual, delta) / norm2[use]
    residual -= np.clip(u, 0.0, 1.0)[:, :, None] * delta
    return np.sqrt(np.einsum("ijk,ijk->ij", residual, residual).min(axis=1))


def _inner(count, distances):
    n = len(distances)
    return dict(
        inner_n=count,
        inner_valid=n,
        inner_coverage=n / count if count else None,
        inner_raw_m=float(np.mean(distances)) if n else None,
        inner_m=float((np.minimum(distances, 1.0).sum() + (count - n)) / count) if count else None,
    )


def score(predictions, truth, multi=None):
    """Score one floor without substituting zero IoU for a missing room.

    Missing predictions cost 1 m only in the clipped reference measure. All
    annotated rooms remain in the floor union, including unobserved rooms.
    """
    ref = inner_reference(truth, multi)
    rooms, target, estimates, distances = {}, [], [], []
    valid = failed = missing = 0
    for room, label in truth.items():
        prediction = predictions.get(room)
        gt, pred = _footprint(label), _footprint(prediction)
        if gt is not None:
            target.append(gt)
        if pred is not None:
            estimates.append(pred)
            valid += 1
            state = "ok"
        elif not prediction or prediction.get("status") in _MISSING:
            missing += 1
            state = "missing"
        else:
            failed += 1
            state = "failed"
        points = ref.get(room, ())
        errors = _distance(points, pred) if pred is not None and len(points) else np.empty(0)
        distances.append(errors)
        rooms[room] = dict(
            status=state,
            gt_valid=gt is not None,
            reason=prediction.get("status") if prediction else None,
            multi=multi is None or room in multi,
            **_planar(pred, gt),
            **_inner(len(points), errors),
        )
    p = unary_union(estimates) if estimates else None
    g = unary_union(target) if target and len(target) == len(truth) else None
    ious = [row["iou2d"] for row in rooms.values() if row["iou2d"] is not None]
    return dict(
        rooms=rooms,
        n=len(truth),
        gt_valid=len(target),
        valid=valid,
        failed=failed,
        missing=missing,
        coverage=valid / len(truth) if truth else None,
        room_iou=float(np.mean(ious)) if ious else None,
        room_iou_n=len(ious),
        overlap_m2=max(0.0, sum(poly.area for poly in estimates) - p.area) if estimates else None,
        **_planar(p, g),
        **_inner(sum(map(len, ref.values())), np.concatenate(distances) if distances else []),
    )
