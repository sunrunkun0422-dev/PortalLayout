"""Metric four-view geometry. Only the scoring functions consume room annotations."""
import json
import time

import numpy as np
from scipy.optimize import least_squares
from shapely.errors import ShapelyError
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.prepared import prep

from experiments.polylayout_four_view import evaluation, radial


def _observations(sample):
    centers = np.asarray(sample["centers"], dtype=float)
    rays = np.asarray(sample["rays"], dtype=float)
    near = np.asarray(sample["near"], dtype=float)
    far = np.asarray(sample["far"], dtype=float)
    opening = np.asarray(sample["opening_mask"] if "opening_mask" in sample
                         else np.asarray(sample["prob"]) >= .47, dtype=bool)
    ceiling = np.asarray(sample.get("ceiling", np.full(len(centers), np.nan)))
    if (near.ndim != 2 or near.shape != far.shape or opening.shape != near.shape
            or centers.shape != (len(near), 2) or rays.shape != near.shape + (2,)
            or ceiling.shape != (len(near),) or len(np.unique(centers, axis=0)) < 2):
        raise ValueError("Invalid multiview geometry")
    return [dict(center=c, rays=r, enclosed=d, extended=f, opening_mask=m, ceiling_m=h)
            for c, r, d, f, m, h in zip(centers, rays, near, far, opening, ceiling)]


def _first_returns(x, normals, centers, rays, cap):
    """First hit and analytic derivatives while the active finite wall stays fixed."""
    rotation = radial._basis(x[0])
    centers = centers @ rotation
    rays = rays @ rotation
    offsets = x[1:]
    # The previous and next wall coordinates bound each finite orthogonal segment.
    previous, following = np.roll(offsets, 1), np.roll(offsets, -1)
    lo = np.minimum(previous, following) - 1e-7
    hi = np.maximum(previous, following) + 1e-7
    denom = rays[:, normals]
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = (offsets - centers[:, normals]) / denom
        tangent = centers[:, 1-normals] + distance * rays[:, 1-normals]
    valid = (abs(denom) > 1e-9) & (tangent >= lo) & (tangent <= hi) & (distance > 1e-6)
    distance = np.where(valid, distance, np.inf)
    wall = np.argmin(distance, axis=1)
    active = np.arange(len(rays)), wall
    distance = distance[active]
    # For q = (center + depth * ray) @ R, dq/dtheta = (q_y, -q_x).
    # A missing return is capped and contributes no local gradient.
    grad = np.zeros((len(rays), len(x)))
    selected = np.flatnonzero(distance < cap)
    w = wall[selected]
    slope = 1. / denom[selected, w]
    grad[selected, 1+w] = slope
    grad[selected, 0] = (2*normals[w]-1) * tangent[selected, w] * slope
    return np.minimum(distance, cap), grad


def _fit(views, confidence, free_space):
    """Joint robust metric fit with confidence and a one-sided free-space penalty."""
    angle = np.angle(radial._axes(views)) / 4.
    normals, offsets, support = radial._initial_shape(views, angle)
    x0 = np.r_[angle, offsets]
    shift = max(.4, .5 * np.median([np.median(v["near"]) for v in views]))
    bounds = np.r_[np.deg2rad(12.), np.full(len(offsets), shift)]
    cap = 3 * max(np.max(v["near"]) for v in views) + shift
    count = min(96, len(views[0]["near"]))
    ids = np.linspace(0, len(views[0]["near"])-1, count, dtype=int)
    centers = np.repeat([v["c"] for v in views], count, axis=0)
    rays = np.concatenate([v["r"][ids] for v in views])
    target = np.concatenate([v["near"][ids] for v in views])
    scaling = np.sqrt(np.clip(confidence[:, ids].ravel(), .1, 1.) * (64./count))
    regularizer = np.diag(np.r_[.1, np.full(len(offsets), .15)])
    last_x = None
    last_jac = None

    def residual(x):
        nonlocal last_x, last_jac
        depth, grad = _first_returns(x, normals, centers, rays, cap)
        error = depth - target
        errors = [scaling * error, regularizer @ (x-x0)]
        derivatives = [scaling[:, None] * grad, regularizer]
        if free_space:
            # A wall strictly in front of the return contradicts observed empty space.
            penalty = np.sqrt(.1) * scaling
            errors.append(penalty * np.minimum(error + .10, 0.))
            derivatives.append((penalty * (error < -.10))[:, None] * grad)
        last_x, last_jac = x.copy(), np.vstack(derivatives)
        return np.concatenate(errors)

    def jacobian(x):
        if not np.array_equal(x, last_x):
            residual(x)
        return last_jac

    sol = least_squares(residual, x0, jac=jacobian, bounds=(x0-bounds, x0+bounds),
                        loss="soft_l1", f_scale=.20, max_nfev=18, ftol=2e-3, xtol=2e-3)
    # Ensure the returned footprint still covers all stations after a topology change.
    stations = [Point(v["c"]) for v in views]
    for step in (1., .5, .25, 0.):
        x = x0 + step*(sol.x - x0)
        polygon = Polygon(radial._ring(normals, x[1:]) @ radial._basis(x[0]).T)
        if polygon.is_valid and polygon.area > .01 and all(polygon.covers(p) for p in stations):
            diag = dict(fitted_rays=len(rays), free_space=free_space,
                        axes_deg=[float(np.rad2deg(x[0]))], step=step,
                        function_evaluations=sol.nfev, initialization_support=[support])
            return polygon, diag
    raise ValueError("No valid fit containing the stations")


def solve(sample, arm, depth=None, weight=None):
    """B1 extended union, B2 near, B3 far, B4 frozen rules, T arms use learned ranges."""
    start = time.monotonic()
    try:
        observations = _observations(sample)
        if arm == "B4":
            return radial.estimate(observations)
        if arm in ("B1", "B2", "B3"):
            depth = sample["near" if arm == "B2" else "far"]
            weight = None
        elif arm not in ("T1", "T2", "T3", "T4", "shift") or depth is None:
            raise ValueError("Unknown arm or missing learned depth")
        depth = np.asarray(depth, dtype=float)
        confidence = np.ones_like(depth) if weight is None else np.asarray(weight, dtype=float)
        if (depth.shape != np.shape(sample["near"]) or confidence.shape != depth.shape
                or not np.isfinite(depth).all() or not np.isfinite(confidence).all() or (depth <= 0).any()):
            raise ValueError("Invalid predicted ranges or weights")
        views = [radial._read(dict(obs, enclosed=d)) for obs, d in zip(observations, depth)]
        if any(len(v["r"]) != depth.shape[1] for v in views):
            raise ValueError("Missing direction in the circular sequence")
        if arm == "B1":
            # The list of original stars encodes their exact union, preserving holes.
            shapes = []
            for view in views:
                rays = view["r"]
                xy = view["c"] + rays * view["near"][:, None]
                shapes.append(Polygon(xy[np.argsort(np.arctan2(rays[:, 1], rays[:, 0]))]))
            union = unary_union(shapes)
            diag = dict(components=len(getattr(union, "geoms", [union])))
        else:
            polygon, diag = _fit(views, confidence, arm in ("T4", "shift"))
            shapes = [polygon]
        heights = [h["ceiling_m"] for h in observations if np.isfinite(h["ceiling_m"]) and h["ceiling_m"] > 0]
        height = float(np.median(heights)) if heights else None
        polygons = [np.asarray(orient(p).exterior.coords[:-1]).tolist() for p in shapes]
        parts = [dict(polygon=p, height_m=height, ceiling_m=height, floor_m=0.) for p in polygons]
        result = dict(status="ok", polygons=polygons, parts=parts, floor_m=0.,
                      height_m=height, ceiling_m=height, diagnostics=diag)
        if len(parts) == 1:
            result.update(parts[0])
    except (ValueError, TypeError, KeyError, IndexError, FloatingPointError,
            np.linalg.LinAlgError, ShapelyError) as exc:
        result = dict(status="radial_failed", reason=str(exc), polygons=[], parts=[])
    result["seconds"] = time.monotonic() - start
    return result


def fit_iou(sample, arm, depth=None, weight=None):
    """Validation-only fast path. Missing geometry stays missing rather than scoring zero."""
    prediction = solve(sample, arm, depth, weight)
    if prediction["status"] != "ok" or sample.get("polygon") is None:
        return float("nan")
    try:
        gt = evaluation._polygon(sample["polygon"])
        pred = evaluation._polygon(prediction)
        if gt.is_empty:
            return float("nan")
        overlap = gt.intersection(pred).area
        return float(overlap / (gt.area + pred.area - overlap))
    except (TypeError, ValueError, ShapelyError):
        return float("nan")


def _sample_boundary(geometry):
    """Sample each edge at equal-length bin centers, with at most 25 cm per bin."""
    for part in getattr(geometry, "geoms", [geometry]):
        for ring in (part.exterior, *part.interiors):
            xy = np.asarray(ring.coords)
            for a, b in zip(xy[:-1], xy[1:]):
                length = np.linalg.norm(b-a)
                if length <= 1e-8:
                    continue
                bins = int(np.ceil(length / .25))
                for i in range(bins):
                    yield a + ((i+.5)/bins) * (b-a), length/bins


def score(prediction, sample):
    """Evaluate complete-room geometry. Weak visibility is an exterior-only GT proxy."""
    height = sample.get("height_m")
    regions = json.loads(str(sample["regions_json"])) if "regions_json" in sample else {}
    truth = dict(polygon=sample.get("polygon"), subregions=regions,
                 height_m=float(height) if height is not None and np.isfinite(height) else None)
    result = evaluation.evaluate(prediction, truth)
    result.update(weak_wall_recall=None, weak_wall_length_m=None,
                  boundary_f1=None, missing_area_ratio=None)
    if result["iou2d"] is None:
        return result
    gt, pred = evaluation._polygon(truth), evaluation._polygon(prediction)
    covered = prep(gt.buffer(1e-6))
    weak_length = weak_hits = recall_hits = precision_hits = 0.
    boundary = None if pred.is_empty else pred.boundary
    for xy, length in _sample_boundary(gt):
        hit = boundary is not None and boundary.distance(Point(xy)) <= .25
        recall_hits += length * hit
        visible = sum(covered.covers(LineString([center, xy])) for center in sample["centers"])
        if visible in (1, 2):
            weak_length += length
            weak_hits += length * hit
    if boundary is not None:
        reference = gt.boundary
        precision_hits = sum(length for xy, length in _sample_boundary(pred)
                             if reference.distance(Point(xy)) <= .25)
    precision = min(1., precision_hits / pred.length) if pred.length else 0.
    recall = min(1., recall_hits / gt.length)
    result.update(weak_wall_recall=weak_hits / weak_length if weak_length else None,
                  weak_wall_length_m=weak_length,
                  boundary_f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
                  missing_area_ratio=float(np.clip(result["missed_area_m2"] / gt.area, 0., 1.)))
    return result
