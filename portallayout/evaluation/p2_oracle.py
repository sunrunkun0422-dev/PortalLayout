"""Camera-centred ZInD XY geometry and regional layout substitutions."""
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from portallayout.evaluation.iou import calc_IoU_2D


CONTACT_M = 1e-6
HOST_PROJECTION_M = 0.02
GROUPS = {
    'Baseline': (),
    'Oracle-HostWall': ('host',),
    'Oracle-PortalVis': ('vis',),
    'Oracle-Host+PortalVis': ('host', 'vis'),
    'Oracle-Host+AdjCorners': ('adj',),
}


@dataclass
class Walls:
    starts: np.ndarray
    ends: np.ndarray
    exterior_count: int

    @classmethod
    def from_polygon(cls, shape):
        exterior = np.asarray(shape.exterior.coords)
        rings = [exterior] + [np.asarray(ring.coords) for ring in shape.interiors]
        return cls(np.concatenate([ring[:-1] for ring in rings]),
                   np.concatenate([ring[1:] for ring in rings]), len(exterior) - 1)


def directions(width):
    theta = 2 * np.pi * ((np.arange(width) + 0.5) / width - 0.5)
    return np.column_stack((-np.sin(theta), np.cos(theta)))


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def intersections(origin, rays, starts, ends):
    """Parameters along each ray; collinear contact is returned separately."""
    v = (ends - starts)[None, :, :]
    d = rays[:, None, :]
    offset = (starts - origin)[None, :, :]
    den = cross(d, v)
    parallel = np.abs(den) <= 1e-12 * np.linalg.norm(d, axis=-1) * np.linalg.norm(v, axis=-1)
    t = np.divide(cross(offset, v), den, out=np.full_like(den, np.inf), where=~parallel)
    s = np.divide(cross(offset, d), den, out=np.full_like(den, np.inf), where=~parallel)
    tolerance = CONTACT_M / np.maximum(np.linalg.norm(v, axis=-1), CONTACT_M)
    t[(s < -tolerance) | (s > 1 + tolerance)] = np.inf
    norm = np.sum(d * d, axis=-1)
    collinear = parallel & (np.abs(cross(offset, d)) <= CONTACT_M * np.sqrt(norm))
    left = np.sum(offset * d, axis=-1) / norm
    right = np.sum((offset + v) * d, axis=-1) / norm
    return t, collinear, np.minimum(left, right), np.maximum(left, right)


def first_hits(origin, rays, walls):
    t, collinear, left, right = intersections(origin, rays, walls.starts, walls.ends)
    left = np.maximum(left, CONTACT_M / np.linalg.norm(rays, axis=1)[:, None])
    t = np.minimum(np.where(t > 0., t, np.inf), np.where(collinear & (right >= left), left, np.inf))
    edge = np.argmin(t, axis=1)
    return t[np.arange(len(rays)), edge], edge


def attach_aperture(segment, walls):
    """Project annotation jitter onto one unambiguous exterior host wall."""
    segment = np.asarray(segment, dtype=float)
    candidates = []
    for index in range(walls.exterior_count):
        a, b = walls.starts[index], walls.ends[index]
        unit = (b - a) / np.linalg.norm(b - a)
        offset = (segment - a) @ unit
        pinned = a + np.clip(offset, 0, np.linalg.norm(b - a))[:, None] * unit
        distance = np.linalg.norm(pinned - segment, axis=1)
        if max(distance) <= HOST_PROJECTION_M and np.linalg.norm(pinned[1] - pinned[0]) > CONTACT_M:
            candidates.append((index, pinned))
    if len(candidates) != 1:
        raise ValueError('ambiguous_host_wall' if candidates else 'opening_off_host_wall')
    return candidates[0]


def portal_visibility(points, edges, source, target_walls, source_walls, target_portal, source_portal):
    """Test the B exit, the A entry, and the final A wall in that order."""
    target_id, target_segment = target_portal
    source_id, source_segment = source_portal
    rays = points - source
    nonzero = np.linalg.norm(rays, axis=1) > CONTACT_M
    visible = np.zeros(len(points), dtype=bool)
    blocked = visible.copy()
    if not nonzero.any():
        return visible, blocked

    rays = rays[nonzero]
    epsilon = CONTACT_M / np.linalg.norm(rays, axis=1)
    hits, _, _, _ = intersections(
        source, rays, np.array([source_segment[0], target_segment[0]]),
        np.array([source_segment[1], target_segment[1]]))
    out, enter = hits.T
    aperture = ((out > epsilon) & (enter >= out - epsilon) &
                (enter < 1 - epsilon) & (edges[nonzero] != target_id))
    clear = aperture.copy()
    for walls, host, contact, stop in (
        (source_walls, source_id, out, np.ones(len(rays))),
        (target_walls, target_id, enter, np.ones(len(rays))),
    ):
        t, col, lo, hi = intersections(source, rays, walls.starts, walls.ends)
        eps = epsilon[:, None]
        limit = np.where(np.isfinite(stop), stop, 0.)[:, None]
        portal_contact = np.where(np.isfinite(contact), contact, -1.)
        wall_hit = (t > eps) & (t < limit - eps)
        wall_hit[:, host] &= np.abs(t[:, host] - portal_contact) > epsilon
        overlap = col & (lo < limit - eps) & (hi > eps)
        clear &= ~(wall_hit | overlap).any(axis=1)
    visible[nonzero] = clear
    blocked[nonzero] = aperture & ~clear
    return visible, blocked


def wall_intervals(target, source, source_walls, target_portal, source_portal):
    """Exact visibility between angular events, up to the contact tolerance."""
    a0, a1 = target.starts, target.ends
    event_points = list(np.vstack((a0, source_walls.starts, target_portal[1], source_portal[1])))
    for start, end in zip(source_walls.starts, source_walls.ends):
        t, _, _, _ = intersections(start, (end - start)[None], a0, a1)
        event_points.extend(start + t[0, k] * (end - start)
                            for k in np.flatnonzero((t[0] >= 0) & (t[0] <= 1)))
    events = np.asarray(event_points)
    cuts = [np.tile([0., 1.], (len(a0), 1))]
    for origin, vertices in ((np.zeros(2), a0), (source, events)):
        rays = vertices - origin
        rays = rays[np.linalg.norm(rays, axis=1) > CONTACT_M]
        ray_t, _, _, _ = intersections(origin, rays, a0, a1)
        v = a1 - a0
        den = cross(rays[:, None], v[None])
        s = np.divide(cross((a0 - origin)[None], rays[:, None]), den,
                      out=np.zeros_like(den), where=np.isfinite(ray_t) & (ray_t > 0))
        cuts.append(np.clip(s.T, 0., 1.))
    samples = []
    for i, values in enumerate(np.concatenate(cuts, axis=1)):
        params = np.unique(values)
        samples.extend((i, a, b) for a, b in zip(params[:-1], params[1:]) if b - a > 1e-10)
    if not samples:
        return {}
    ids, lo, hi = map(np.asarray, zip(*samples))
    mid = a0[ids] + ((lo + hi) / 2)[:, None] * (a1 - a0)[ids]
    flags, _ = portal_visibility(mid, ids, source, target, source_walls, target_portal, source_portal)
    distance, _ = first_hits(np.zeros(2), mid, target)
    flags &= np.abs(distance - 1) * np.linalg.norm(mid, axis=1) <= CONTACT_M
    result = {}
    for i, a, b in zip(ids[flags], lo[flags], hi[flags]):
        result.setdefault(int(i), []).append((float(a), float(b)))
    return result


def merged_intervals(intervals):
    result = []
    for lo, hi in sorted(intervals):
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result


def coverage(regions, edge, walls):
    host = set().union(*(r['host'] for r in regions))
    vis = np.logical_or.reduce([r['vis'] for r in regions]) & ~np.isin(edge, list(host))
    intervals = {}
    for region in regions:
        for i, spans in region['intervals'].items():
            if i not in host:
                intervals.setdefault(i, []).extend(spans)
    lengths = np.linalg.norm(walls.ends - walls.starts, axis=1)
    length_host = float(sum(lengths[i] for i in host))
    length_vis = float(sum(lengths[i] * sum(b - a for a, b in merged_intervals(spans))
                           for i, spans in intervals.items()))
    ext = walls.exterior_count
    adjacent = host | {(i + step) % ext for i in host for step in (-1, 1)}
    masks = {'host': np.isin(edge, list(host)), 'vis': vis, 'adj': np.isin(edge, list(adjacent))}
    masks['combined'] = masks['host'] | vis
    masks['other'] = ~masks['combined']
    perimeter = float(lengths[:ext].sum())
    # Interior polygon rings act as occluders. Perimeter includes them.
    perimeter += float(lengths[ext:].sum())
    result = {'perimeter_m': perimeter, 'columns': len(edge)}
    for key, length in (('host', length_host), ('vis', length_vis), ('combined', length_host + length_vis)):
        result.update({key + '_m': length, key + '_perimeter_pct': 100 * length / perimeter,
                       key + '_columns': int(masks[key].sum()), key + '_column_pct': float(100 * masks[key].mean())})
    return masks, result


def mean_median(values):
    return [float(np.mean(values)), float(np.median(values))] if len(values) else [None, None]


def score_variants(pred, truth, grid, edge, walls, shape, raw_shape, masks, eval_masks):
    from portallayout.evaluation.floor_metrics import FloorMetricProtocol, wall_distances

    v = (walls.ends - walls.starts)[edge]
    normal_factor = np.abs(cross(grid, v)) / np.linalg.norm(v, axis=1)
    segments = [{'endpoints': [a, b]} for a, b in zip(walls.starts, walls.ends)]
    result = {}

    for name, regions in GROUPS.items():
        replace = np.logical_or.reduce([masks[r] for r in regions]) if regions else np.zeros(len(pred), bool)
        depth = np.where(replace, truth, pred)
        assert np.array_equal(depth[~replace], pred[~replace])
        coords = depth[:, None] * grid
        candidate = Polygon(coords)
        valid = candidate.is_valid and candidate.area > 0
        sample = {'iou_pct': None, 'repaired_iou_pct': None, 'wall_distance_cm': None,
                  'status': 'ok' if valid else 'invalid_polygon'}
        if valid:
            if not shape.interiors:
                sample['iou_pct'] = 100 * calc_IoU_2D(coords, np.asarray(shape.exterior.coords))
            else:
                sample['iou_pct'] = 100 * candidate.intersection(shape).area / candidate.union(shape).area
        else:
            fixed = candidate.buffer(0)
            if not fixed.is_empty and fixed.is_valid:
                sample['repaired_iou_pct'] = 100 * fixed.intersection(shape).area / fixed.union(shape).area
        if valid:
            predicted = [{'endpoints': [a, b]} for a, b in zip(coords, np.roll(coords, -1, axis=0))]
            sample['wall_distance_cm'] = wall_distances({'walls': predicted}, {'walls': segments},
                                                        FloorMetricProtocol())['distance_cm']
        if not regions:
            sample['single_room_raw_iou_pct'] = (
                100 * candidate.intersection(raw_shape).area / candidate.union(raw_shape).area
                if valid and raw_shape is not None else None)
        radial = 100 * np.abs(depth - truth)
        for region, mask in eval_masks.items():
            for metric, values in (('radial', radial), ('normal', radial * normal_factor)):
                sample[region + '_' + metric + '_mean_cm'], sample[region + '_' + metric + '_median_cm'] = mean_median(values[mask])
        result[name] = sample
    return result
