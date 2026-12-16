"""Finite support-wall evidence from four metric radial observations."""
from itertools import combinations

import numpy as np


def _surface(obs):
    rays = np.asarray(obs["rays"])
    center = np.asarray(obs["center"])
    near, far = np.asarray(obs["enclosed"]), np.asarray(obs["extended"])
    points = center + near[:, None]*rays
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    direction = tangent / np.maximum(length[:, None], 1e-9)
    # A single-view closure can span an actual doorway. Exclude opening columns
    # and disagreement of the near and far surfaces from solid-wall evidence.
    solid = np.isfinite(near) & np.isfinite(far) & (near > 0) & (far > 0)
    solid &= np.abs(near-far) <= np.maximum(.12, .06*near)
    solid &= (length > .01) & (length < np.maximum(.40, .15*near))
    for start, end in obs.get("raw_intervals", []):
        solid[(np.arange((end-start) % len(rays)+1) + start) % len(rays)] = False
    return dict(points=points, direction=direction, solid=solid, near=near, far=far, rays=rays, center=center)


def _merge(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + 1e-7:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def _wall_pieces(view, origin, axis, normal, width):
    relative = view["points"] - origin
    abscissa = relative @ axis
    on_line = np.abs(relative @ normal) <= min(.20, max(.08, .10*width))
    tangent_agrees = np.abs(view["direction"] @ axis) >= np.cos(np.deg2rad(20))
    valid = view["solid"] & on_line & tangent_agrees
    # Require a run of three adjacent samples even at the panorama seam; an
    # isolated pair of spatially separated returns cannot supply a wall.
    edges = valid & np.roll(valid, -1) & (np.roll(valid, -2) | np.roll(valid, 1))
    a, b = abscissa[edges], np.roll(abscissa, -1)[edges]
    pieces = _merge(zip(np.minimum(a, b), np.maximum(a, b)))
    return [(a, b) for a, b in pieces if b-a >= .12]


def supported_flanks(views, segment):
    """Return observed left/right wall spans touching the jambs in at least two views."""
    width = np.linalg.norm(segment[1] - segment[0])
    axis = (segment[1] - segment[0]) / width
    normal = np.array([-axis[1], axis[0]])
    walls = [_wall_pieces(v, segment[0], axis, normal, width) for v in views]
    overlapping = []
    for i, j in combinations(range(len(walls)), 2):
        if np.linalg.norm(views[i]["center"]-views[j]["center"]) < .25:
            continue
        for start, end in walls[i]:
            for a, b in walls[j]:
                lo, hi = max(a, start), min(b, end)
                if hi-lo >= .10:
                    overlapping.append((lo, hi))
    # Only ranges actually supported by two viewpoints are merged. The small
    # jamb tolerance accommodates a missing edge token, never intermediate gaps.
    snap = min(.18, max(.08, .12*width))
    left = right = 0.
    for a, b in _merge(overlapping):
        if a < -.15 and b >= -snap:
            left = max(left, -a)
        if b > width+.15 and a <= width+snap:
            right = max(right, b-width)
    return left, right


def corroborating_views(views, segment):
    """Confirm that covered rays meet the short interface, then reach beyond it."""
    width = np.linalg.norm(segment[1] - segment[0])
    axis = (segment[1] - segment[0]) / width
    normal = np.array([-axis[1], axis[0]])
    confirmed = set()
    for i, view in enumerate(views):
        rays, center = view["rays"], view["center"]
        den = rays @ normal
        t = np.divide((segment[0]-center) @ normal, den, out=np.zeros_like(den),
                      where=np.abs(den) > .15)
        col = (center-segment[0]) @ axis + t * (rays @ axis)
        through = ((t > 0) & (col >= .1*width) & (col <= .9*width) &
                   (np.abs(view["near"]-t) <= np.maximum(.12,.07*t)) &
                   (view["far"] > t + np.maximum(.20,.08*t)))
        if np.any(through & np.roll(through, 1)):
            confirmed.add(i)
    return confirmed


def tip_tolerance(views, point, axis):
    """Two observations' angular sampling bound at the measured wall tip."""
    normal = np.array([-axis[1], axis[0]])
    gaps = []
    for view in views:
        ray = point - view["center"]
        depth = np.linalg.norm(ray)
        incidence = abs(ray @ normal) / max(depth, 1e-8)
        if incidence > .15:
            gaps.append(1.5 * (2*np.pi/len(view["rays"])) * depth/incidence)
    return min(.18, sorted(gaps)[1]) if len(gaps) >= 2 else 0.


def shared_walls(views, segment, groups):
    """Within-group vs alternate-pair evidence on walls away from the interface."""
    axis = segment[1]-segment[0]
    normal = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    shared = np.zeros((4, 4))
    for i, view in enumerate(views):
        allowed = view["solid"] & (abs((view["points"]-segment[0]) @ normal) > .25)
        points = view["points"][allowed]
        if len(points) < 3:
            continue
        for j, other in enumerate(views):
            if j == i:
                continue
            delta = points - other["center"]
            depth = np.linalg.norm(delta, axis=1)
            bearing = np.arctan2(delta[:, 1], delta[:, 0])
            theta0 = np.arctan2(other["rays"][0, 1], other["rays"][0, 0])
            n = len(other["rays"])
            idx = np.rint((bearing-theta0) * (n / (2*np.pi))).astype(int) % n
            agree = (other["solid"][idx] & (np.abs(other["near"][idx]-depth) <= np.maximum(.15, .05*depth))
                     & (np.abs(np.sum(view["direction"][allowed]*other["direction"][idx], axis=1)) >= np.cos(np.deg2rad(20))))
            shared[i,j] = agree.mean()
    shared = (shared+shared.T)/2
    (a,b), (c,d) = groups
    within = (shared[a,b]+shared[c,d])/2
    alternate = max((shared[a,c]+shared[b,d])/2, (shared[a,d]+shared[b,c])/2)
    return float(within), float(alternate)


def surfaces(observations):
    return [_surface(obs) for obs in observations]
