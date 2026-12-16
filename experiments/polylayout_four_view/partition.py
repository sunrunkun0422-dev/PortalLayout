"""Propose a single observable, finite cut using four predicted 1D observations."""
from itertools import combinations

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from . import wall_support

def _result(reason, stats, groups=None, segment=None):
    return {"groups": groups, "segment": segment, "features": stats, "reason": reason}


def _align(reference, segment):
    errors = [np.max(np.linalg.norm(reference - ordered, axis=1)) for ordered in (segment, segment[::-1])]
    return (segment, errors[0]) if errors[0] <= errors[1] else (segment[::-1], errors[1])


def _similarity(reference, segment):
    aligned, error = _align(reference, segment)
    axis_a, axis_b = reference[1] - reference[0], aligned[1] - aligned[0]
    width_a, width_b = np.linalg.norm(axis_a), np.linalg.norm(axis_b)
    tolerance = min(.60, max(.25, .35 * min(width_a, width_b)))
    direction = np.dot(axis_a, axis_b) / (width_a * width_b)
    if error > tolerance or direction < np.cos(np.radians(25)) or min(width_a, width_b) < .55 * max(width_a, width_b):
        return None
    return aligned, error


def _reprojection_error(segment, observed, center):
    """Maximum endpoint bearing error, normalized by the observed angular width."""
    def bearings(seg):
        difference = seg - center
        return np.arctan2(difference[:, 1], difference[:, 0])

    def angle(delta):
        return np.abs(np.arctan2(np.sin(delta), np.cos(delta)))

    expected = bearings(observed)
    width = float(angle(expected[1] - expected[0]))
    return float(np.max(angle(bearings(segment) - expected)) / max(width, np.radians(2)))


def _segments(observations):
    per_view = []
    for view in observations:
        entries = []
        for opening in view["openings"]:
            segment = np.asarray(opening["endpoints"], dtype=float)
            confidence = float(opening["confidence"])
            if (segment.shape == (2, 2) and np.isfinite(segment).all() and np.isfinite(confidence)
                    and 0 <= confidence <= 1 and np.linalg.norm(segment[1] - segment[0]) > .10):
                entries.append((segment, confidence))
        per_view.append(entries)
    return per_view


def _consensus(per_view, centers):
    # At most one observation per station can support any physical interface.
    seen = set()
    for entries in per_view:
        for seed, _ in entries:
            support = []
            for station, openings in enumerate(per_view):
                choices = []
                for index, (segment, score) in enumerate(openings):
                    match = _similarity(seed, segment)
                    if match is not None:
                        choices.append((match[1], index, match[0], score))
                if choices:
                    _, index, segment, score = min(choices, key=lambda entry: entry[:2])
                    support.append((station, index, segment, score))
            key = tuple((station, index) for station, index, _, _ in support)
            if len(key) < 2 or key in seen:
                continue
            seen.add(key)
            weights = np.maximum([item[3] for item in support], 1e-6)
            segment = np.average([item[2] for item in support], axis=0, weights=weights)
            residual = max(_align(segment, observed)[1] for _, _, observed, _ in support)
            projection = max(_reprojection_error(segment, observed, centers[i])
                             for i, _, observed, _ in support)
            if projection <= .50:
                yield segment, [i for i, _, _, _ in support], {
                    "support_views": float(len(support)), "endpoint_residual_m": float(residual),
                    "reprojection_fraction": projection, "opening_confidence": float(np.mean(weights))}


def _footprints(observations, centers):
    result = []
    for observation, center in zip(observations, centers):
        rays = np.asarray(observation["rays"], dtype=float)
        extent = np.asarray(observation["extended"], dtype=float)
        if (extent.ndim != 1 or len(extent) < 8 or rays.shape != (len(extent), 2)
                or not np.isfinite(rays).all() or not np.isfinite(extent).all() or (extent <= 0).any()
                or not np.allclose(np.linalg.norm(rays, axis=1), 1., atol=1e-4)):
            raise ValueError("invalid metric radial footprint")
        polygon = Polygon(center + extent[:, None] * rays)
        if not polygon.is_valid or not polygon.contains(Point(center)):
            raise ValueError("self-crossing or invalid radial footprint")
        result.append(polygon)
    return result


def _cut(footprint, parts, centers, segment, support, features, views, observed=(0., 0.), corroborated=()):
    axis = segment[1] - segment[0]
    width = float(np.linalg.norm(axis))
    # Give each detected jamb a finite tolerance; global half-plane clipping
    # would also close distinct corridors that happen to be collinear.
    snap = min(.40, max(.12, .15 * width + features["endpoint_residual_m"]))
    length_left, length_right = observed
    supported_wall = max(observed) > 0
    # Only a small finite tip allowance covers discrete sampling of a jamb-wall
    # junction. Repeated returns determine how far the wall extends.
    unit = axis / width
    pad_left = pad_right = snap
    if length_left:
        tip = segment[0] - length_left*unit
        pad_left = max(snap, length_left + wall_support.tip_tolerance(views, tip, unit))
    if length_right:
        tip = segment[1] + length_right*unit
        pad_right = max(snap, length_right + wall_support.tip_tolerance(views, tip, unit))
    barrier = LineString([segment[0] - pad_left*unit, segment[1] + pad_right*unit]).buffer(.04, cap_style=2)
    cut = footprint.difference(barrier)
    if cut.geom_type != "MultiPolygon":
        return None
    areas = [piece for piece in cut.geoms if piece.area >= .02 * footprint.area]
    if len(areas) != 2:
        return None
    groups = [[i for i, center in enumerate(centers) if area.contains(Point(center))] for area in areas]
    supported_views = set(support).union(corroborated)
    if sorted(map(len, groups)) != [2, 2] or not all(set(side).intersection(supported_views) for side in groups):
        return None
    groups.sort(key=lambda side: side[0])
    baselines, complement = [], []
    for a, b in groups:
        baselines.append(float(np.linalg.norm(centers[a] - centers[b])))
        union = parts[a].union(parts[b]).area
        complement.append((union - max(parts[a].area, parts[b].area)) / union)
    if min(baselines) < .25:
        return None
    clearance = min(LineString(segment).distance(Point(center)) for center in centers)
    if clearance < .12:
        return None
    within, alternate = wall_support.shared_walls(views, segment, groups)
    margin = within - alternate
    if supported_wall and margin <= 0:
        return None
    features = dict(features, width_m=width, min_baseline_m=min(baselines),
                    min_center_clearance_m=float(clearance), min_extra_visible_fraction=float(min(complement)),
                    min_component_area_fraction=min(area.area for area in areas) / footprint.area,
                    observed_wall_route=float(supported_wall), flank_total_m=float(length_left+length_right),
                    shared_wall_within=within, shared_wall_alternate=alternate, shared_wall_margin=margin,
                    additional_through_views=float(len(set(corroborated)-set(support))))
    score = (features["support_views"] / 4 + features["opening_confidence"] +
             features["min_extra_visible_fraction"] - features["reprojection_fraction"])
    features["candidate_score"] = float(score + margin if supported_wall else score)
    return groups, features


def propose(observations, *, route="observed_walls"):
    """Output a 2+2 grouping in input order, or a reason to keep the whole room."""
    if len(observations) != 4:
        raise ValueError("four observations required")
    if route not in ("conservative", "observed_walls"):
        raise ValueError("unknown partition route")
    centers = np.asarray([view["center"] for view in observations], dtype=float)
    if centers.shape != (4, 2) or not np.isfinite(centers).all():
        raise ValueError("invalid station centers")
    stats = {"opening_count": 0., "matched_proposals": 0., "feasible_proposals": 0.}
    if any(np.linalg.norm(centers[a] - centers[b]) < 1e-4 for a, b in combinations(range(4), 2)):
        return _result("duplicate_station", stats)
    per_view = _segments(observations)
    stats["opening_count"] = float(sum(map(len, per_view)))
    candidates = list(_consensus(per_view, centers))
    stats["matched_proposals"] = float(len(candidates))
    if not candidates:
        return _result("no_multiview_opening", stats)
    parts = _footprints(observations, centers)
    footprint = unary_union(parts)
    if footprint.geom_type != "Polygon":
        return _result("disconnected_observations", stats)
    views = wall_support.surfaces(observations)
    ranked = []
    for segment, support, features in candidates:
        candidate = _cut(footprint, parts, centers, segment, support, features, views)
        if candidate is None and route == "observed_walls":
            flanks = wall_support.supported_flanks(views, segment)
            if max(flanks) > 0:
                corroborated = wall_support.corroborating_views(views, segment)
                candidate = _cut(footprint, parts, centers, segment, support, features, views, flanks, corroborated)
        if candidate is not None:
            groups, features = candidate
            ranked.append((features["candidate_score"], groups, segment, features))
    stats["feasible_proposals"] = float(len(ranked))
    if not ranked:
        return _result("no_supported_two_by_two_cut", stats)
    ranked.sort(key=lambda entry: -entry[0])
    best, groups, segment, features = ranked[0]
    alternatives = [item for item in ranked[1:] if item[1] != groups or _similarity(segment, item[2]) is None]
    if alternatives and best - alternatives[0][0] <= .10:
        return _result("ambiguous_cut", dict(stats, **features))
    return _result("candidate", dict(stats, **features), groups, segment.tolist())
