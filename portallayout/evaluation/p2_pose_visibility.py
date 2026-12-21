"""Robust two-aperture ray tests and prediction-only pose correction."""
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point, Polygon

from portallayout.evaluation.p2_oracle import CONTACT_M, first_hits, intersections
from portallayout.geometry.floor_geometry import similarity

NOMINAL_CAMERA_M = 1.60


def exterior_normal(vertices, index, ccw):
    delta = vertices.ends[index] - vertices.starts[index]
    normal = np.array([delta[1], -delta[0]]) / np.linalg.norm(delta)
    return normal if ccw else -normal


@dataclass(frozen=True)
class PortalRays:
    source: np.ndarray
    target_walls: object
    source_walls: object
    target_portal: tuple
    source_portal: tuple
    target_normal: np.ndarray
    source_normal: np.ndarray
    camera_outside: bool

    def hits(self, points, edges):
        rays = points - self.source
        distance = np.linalg.norm(rays, axis=1)
        valid = distance > CONTACT_M
        ray = rays[valid]
        eps = CONTACT_M / distance[valid]
        b, a = self.source_portal[1], self.target_portal[1]
        t, _, _, _ = intersections(self.source, ray, np.stack((b[0], a[0])), np.stack((b[1], a[1])))
        out, enter = t.T
        both = ((out > eps) & (out < 1 - eps) & (enter > eps) & (enter < 1 - eps)
                & (edges[valid] != self.target_portal[0]))
        gap = np.full(len(ray), np.nan)
        gap[both] = (enter[both] - out[both]) * distance[valid][both]
        facing = (ray @ self.target_normal < 0) & (ray @ self.source_normal > 0)
        return valid, ray, eps, out, enter, both, gap, facing

    def mid(self, points, edges, penetration_tol):
        visible = np.zeros(len(points), bool)
        blocked = visible.copy()
        if (not self.camera_outside
                or (self.source - self.target_portal[1][0]) @ self.target_normal <= CONTACT_M):
            return visible, blocked
        valid, rays, eps, out, enter, both, gap, facing = self.hits(points, edges)
        aperture = both & facing & (gap >= -penetration_tol - CONTACT_M)
        if not aperture.any():
            return visible, blocked
        rays, eps, out, enter = (x[aperture] for x in (rays, eps, out, enter))
        ta, ca, la, ha = intersections(self.source, rays, self.target_walls.starts, self.target_walls.ends)
        tb, cb, lb, hb = intersections(self.source, rays, self.source_walls.starts, self.source_walls.ends)
        upper = 1 - eps[:, None]
        lower = np.maximum(out, enter)[:, None] + eps[:, None]
        hit_a = ((ta > lower) & (ta < upper)) | (ca & (la < upper) & (ha > lower))
        hit_b = (tb > eps[:, None]) & (tb < upper)
        host = self.source_portal[0]
        hit_b[:, host] &= np.abs(tb[:, host] - out) > eps
        hit_b |= cb & (lb < upper) & (hb > eps[:, None])
        good = ~(hit_a.any(axis=1) | hit_b.any(axis=1))
        indices = np.flatnonzero(valid)[aperture]
        visible[indices] = good
        blocked[indices] = ~good
        return visible, blocked

    def diagnostic(self, points, edges):
        _, _, eps, out, enter, both, gap, facing = self.hits(points, edges)
        eligible = both & self.camera_outside
        return {
            'camera_in_target_or_boundary': not self.camera_outside,
            'raw_double_hit_columns': int(both.sum()),
            'double_hit_columns': int(eligible.sum()),
            'facing_columns': int((eligible & facing).sum()),
            'strict_order_columns_before_occlusion': int((eligible & (enter >= out - eps)).sum()),
            'delta_d_max_m': float(gap[eligible].max()) if eligible.any() else None,
            'double_hit_gaps_m': gap[eligible].tolist(),
        }

    def wall_intervals(self, penetration_tol, step_m):
        if (not self.camera_outside
                or (self.source - self.target_portal[1][0]) @ self.target_normal <= CONTACT_M):
            return {}
        result = {}
        for edge, (a, b) in enumerate(zip(self.target_walls.starts, self.target_walls.ends)):
            if edge == self.target_portal[0]:
                continue
            count = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
            for start in range(0, count, 512):
                index = np.arange(start, min(start + 512, count))
                mid = a + ((index + .5) / count)[:, None] * (b - a)
                good, _ = self.mid(mid, np.full(len(mid), edge), penetration_tol)
                if good.any():
                    sample = mid[good]
                    distance, _ = first_hits(np.zeros(2), sample, self.target_walls)
                    is_first = np.abs(distance - 1) * np.linalg.norm(sample, axis=1) <= CONTACT_M
                    ids = index[good][is_first]
                    if len(ids):
                        spans = result.setdefault(edge, [])
                        starts = np.r_[0, np.flatnonzero(np.diff(ids) > 1) + 1]
                        ends = np.r_[starts[1:] - 1, len(ids) - 1]
                        spans.extend(zip((ids[starts] / count).tolist(), ((ids[ends] + 1) / count).tolist()))
        return result


def predicted_external_normal(geometry, contour):
    if not geometry.get('geometry_valid') or geometry.get('gt_available_to_geometry') is not False:
        raise ValueError('missing_predicted_portal')
    ends = np.asarray(geometry.get('endpoints_local'), dtype=float)
    normal = np.asarray(geometry.get('wall_normal'), dtype=float)
    if (ends.shape != (2, 2) or normal.shape != (2,) or not np.isfinite(ends).all()
            or not np.isfinite(normal).all() or np.linalg.norm(normal) <= 1e-9
            or np.linalg.norm(ends[1] - ends[0]) <= 1e-9):
        raise ValueError('invalid_predicted_portal')
    polygon = Polygon(contour)
    if not polygon.is_valid or not polygon.contains(Point(0, 0)):
        raise ValueError('invalid_predicted_contour')
    normal = normal / np.linalg.norm(normal)
    center = ends.mean(axis=0)
    width = np.linalg.norm(ends[1] - ends[0])
    # Test several offsets because the fitted portal line may sit off the radial contour.
    votes = set()
    for fraction in (.05, .10, .20):
        step = fraction * width * normal
        minus = polygon.contains(Point(center - step))
        plus = polygon.contains(Point(center + step))
        if minus != plus:
            votes.add(1 if minus else -1)
    if len(votes) != 1:
        raise ValueError('ambiguous_predicted_outward_normal')
    return center, normal * votes.pop()


def depenetrate(geometry, predicted_contour, reverse, min_wall_thickness):
    """Consume only M2 prediction records and a predicted local contour."""
    pose = geometry['relative_pose']
    if pose.get('coordinate_system') != 'ZInD panorama-A local xy':
        raise ValueError('invalid_prediction_coordinate_frame')
    transform = similarity(pose['T_B_to_A'])
    a, b = ('B', 'A') if reverse else ('A', 'B')
    if reverse:
        transform = np.linalg.inv(transform)
    target = geometry.get('portal_geometry_' + a) or {}
    source = geometry.get('portal_geometry_' + b) or {}
    try:
        center, normal = predicted_external_normal(target, predicted_contour)
        ends = np.asarray(source.get('endpoints_local'), dtype=float)
        if (not source.get('geometry_valid') or source.get('gt_available_to_geometry') is not False
                or ends.shape != (2, 2) or not np.isfinite(ends).all()
                or np.linalg.norm(ends[1] - ends[0]) <= 1e-9):
            raise ValueError('missing_predicted_source_portal')
    except (ValueError, TypeError) as exc:
        return transform, {'status': str(exc), 'shift_nominal_m': 0., 'separation_nominal_m': None}

    source_center = transform[:2, :2] @ ends.mean(axis=0) + transform[:2, 2]
    separation = float((source_center - center) @ normal)
    shift = max(0., min_wall_thickness / NOMINAL_CAMERA_M - separation)
    corrected = transform.copy()
    corrected[:2, 2] += shift * normal
    return corrected, {'status': 'corrected' if shift else 'already_separated',
                       'shift_nominal_m': shift * NOMINAL_CAMERA_M,
                       'separation_nominal_m': separation * NOMINAL_CAMERA_M,
                       'normal': normal.tolist()}
