"""Bounded wall moves in one metric frame, independent of room annotations."""

from itertools import combinations

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

MODES = ("separate", "overlap", "walls", "joint")


def edges(poly, observations):
    xy = np.array(orient(poly).exterior.coords[:-1])
    vector = np.roll(xy, -1, axis=0) - xy
    length = np.linalg.norm(vector, axis=1)
    tangent = vector / np.maximum(length[:, None], 1e-8)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    wall = np.sum(normal * xy, axis=1)
    supported = []
    for p, n, t, size in zip(xy, normal, tangent, length):
        diff = observations - p
        x = diff @ t
        supported.append(np.count_nonzero((x > 0) & (x < size) & (abs(diff @ n) < 0.25)) >= 2)
    return xy, normal, tangent, wall, length, supported


def potential_links(data):
    links = []
    for a, b in combinations(data, 2):
        x, n, t, d, l, s = data[a]
        y, m, _, e, h, z = data[b]
        for i, j in zip(*np.where(n @ m.T < -np.cos(np.deg2rad(10)))):
            if not (s[i] and z[j]):
                continue
            segment = y[[j, (j + 1) % len(y)]] - x[i]
            lo, hi = sorted(segment @ t[i])
            width = min(hi, l[i]) - max(0.0, lo)
            distance = float(np.mean(segment @ n[i]))
            if width >= 0.4 and abs(distance) <= 0.25:
                links.append((a, i, b, j, distance, width))
    return links


def refine(initial, samples, mode):
    if mode not in MODES:
        raise ValueError("unknown floor variant")
    if mode == "separate":
        return dict(initial), dict(links=0, updates=0)
    # Single-view footprints remain fixed, but still constrain overlaps.
    data = {k: edges(initial[k], r["points"]) for k, r in samples.items()}
    links = potential_links(data) if mode in ("walls", "joint") else []
    shifts = {k: np.zeros(len(d[0])) for k, d in data.items()}
    result = dict(initial)
    updates = 0
    for order in (sorted(data), sorted(data, reverse=True)):
        for k in order:
            x, n, t, d, l, s = data[k]
            touched = [p for p in links if k in (p[0], p[2])]
            others = [p for key, p in result.items() if key != k and initial[k].distance(p) < 0.55]
            overlap = mode in ("overlap", "joint") and bool(others)
            if not (touched or overlap):
                continue
            centers = [Point(c) for c in samples[k]["centers"]]
            core = initial[k]
            corners = np.stack([np.roll(n, 1, axis=0), n], 1)
            if np.min(abs(np.linalg.det(corners))) < 0.9:
                continue
            inv = np.linalg.inv(corners)

            def objective(p):
                # Symmetric difference anchors the observed shape. Strongly
                # supported walls are more costly to move.
                value = 0.32 * core.symmetric_difference(p).area
                value += np.sum(l * abs(shifts[k]) * np.asarray(s) * 0.17)
                if overlap:
                    value += sum(p.intersection(q).area for q in others)
                for a, i, b, j, gap, length in touched:
                    value += 0.8 * length * abs(gap - shifts[a][i] - shifts[b][j])
                return value

            current = objective(result[k])
            for idx in range(len(x)):
                options = {0.0}
                if overlap:
                    options.update([-0.10, -0.20, -0.25])
                for a, i, b, j, gap, width in touched:
                    if (k, idx) == (a, i):
                        options.add(gap - shifts[b][j])
                    elif (k, idx) == (b, j):
                        options.add(gap - shifts[a][i])
                best = shifts[k][idx]
                for shift in sorted(options):
                    if abs(shift) > 0.25 or shift == best:
                        continue
                    shifts[k][idx] = shift
                    w = d + shifts[k]
                    xy = np.einsum("ijk,ik->ij", inv, np.stack([np.roll(w, 1), w], 1))
                    if np.any(np.sum((np.roll(xy, -1, axis=0) - xy) * t, axis=1) < 0.01):
                        continue
                    p = Polygon(xy)
                    if (
                        not p.is_valid
                        or abs(p.area - core.area) > 0.10 * core.area
                        or not all(p.covers(c) for c in centers)
                    ):
                        continue
                    cost = objective(p)
                    if cost < current - 1e-6:
                        current, best, result[k] = cost, shift, p
                        updates += 1
                shifts[k][idx] = best
    return result, dict(links=len(links), updates=updates)


def measure(truth, predicted):
    gt = unary_union(list(truth.values()))
    union = unary_union(list(predicted.values()))
    scores = {
        k: p.intersection(truth[k]).area / p.union(truth[k]).area for k, p in predicted.items()
    }
    return dict(
        floor_iou=gt.intersection(union).area / gt.union(union).area if predicted else None,
        room_iou=float(np.mean(list(scores.values()))) if scores else None,
        overlap=max(0.0, sum(x.area for x in predicted.values()) - union.area),
        missed=gt.difference(union).area,
        excess=union.difference(gt).area,
        rooms=len(truth),
        present=len(predicted),
        missing=sorted(set(truth) - set(predicted)),
        per_room=scores,
    )
