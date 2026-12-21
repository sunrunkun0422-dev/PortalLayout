"""Five local refinement steps for the fixed-direction, no-relations control."""

import numpy as np
from shapely.geometry import Point, Polygon


def _samples(views):
    centers, directions, depths, priors = [], [], [], []
    for view in views:
        center = np.asarray(view["center"], float)
        rays = np.asarray(view["rays"], float)
        depth = np.stack((view["near"], view["far"]), axis=-1).astype(float)
        prob = np.clip(np.asarray(view["prob"], float), 0.0, 1.0)
        mass = np.stack((1.0 - prob, prob), axis=-1)
        mass[~np.isfinite(depth) | (depth <= 0)] = 0.0
        size = np.linalg.norm(rays, axis=1)
        use = np.isfinite(size) & (size > 1e-8) & (mass.sum(axis=1) > 0.0)
        if not np.isfinite(center).all():
            raise ValueError("Nonfinite camera")
        centers.append(np.broadcast_to(center, (int(use.sum()), 2)))
        directions.append(rays[use] / size[use, None])
        depths.append(np.where(mass[use] > 0.0, depth[use], 0.0))
        priors.append(mass[use])
    return tuple(np.concatenate(v) for v in (centers, directions, depths, priors))


def _step(xy, tangents, normals, offsets, observations):
    """Nearest visible finite segment, re-evaluated at the current polygon."""
    centers, rays, depths, prior = observations
    # Solve the ray-plane equation and clip to the moving corner interval.
    cos = rays @ normals.T
    plane = np.sum(xy * normals, axis=1) - centers @ normals.T
    distance = np.full_like(cos, np.inf)
    np.divide(plane, cos, where=cos > 1.0e-6, out=distance)
    along = centers @ tangents.T - np.sum(xy * tangents, axis=1)
    along += np.where(np.isfinite(distance), distance, 0.0) * (rays @ tangents.T)
    width = np.sum((np.roll(xy, -1, axis=0) - xy) * tangents, axis=1)
    distance[(along < -1e-7) | (along > width + 1e-7) | (distance <= 0.0)] = np.inf
    wall = distance.argmin(axis=1)
    row = np.flatnonzero(np.isfinite(distance[np.arange(len(wall)), wall]))
    if not len(row):
        return np.zeros_like(offsets), 0
    j = wall[row]
    residual = distance[row, j, None] - depths[row]
    # Near and far are competing depth modes. The opening probability is the
    # far prior. A Huber loss limits the leverage of unsupported returns.
    z = np.abs(residual) / 0.20
    cost = np.where(z < 1.0, 0.5 * z * z, z - 0.5)
    with np.errstate(divide="ignore"):
        logits = np.log(prior[row]) - cost
    posterior = np.exp(logits - logits.max(axis=1, keepdims=True))
    posterior /= posterior.sum(axis=1, keepdims=True)
    w = posterior / np.maximum(1.0, z) / (0.20**2 * len(row))
    # Depth derivative is 1/cos. A cos² factor suppresses grazing evidence.
    h = np.bincount(j, weights=w.sum(axis=1), minlength=len(xy))
    grad = np.bincount(j, weights=cos[row, j] * (w * residual).sum(axis=1), minlength=len(xy))
    anchor = 1.0 / (0.10**2 * len(xy))
    update = -(grad + anchor * offsets) / (h + anchor + 0.001)
    return np.clip(update, -0.20, 0.20), len(row)


def _fit(points, views, info):
    poly = Polygon(points)
    if not poly.is_valid or poly.area <= 1.0e-8:
        raise ValueError("Invalid initial polygon")
    edge = np.roll(points, -1, axis=0) - points
    length = np.linalg.norm(edge, axis=1)
    if min(length) < 1.0e-7:
        raise ValueError("Collapsed initial wall")
    tangent = edge / length[:, None]
    normal = tangent[:, ::-1] * ([1.0, -1.0] if poly.exterior.is_ccw else [-1.0, 1.0])
    # Two adjacent supporting lines determine each corner. Rotation is frozen.
    system = np.stack((np.roll(normal, 1, axis=0), normal), axis=1)
    if np.min(abs(np.linalg.det(system))) < 1.0e-6:
        raise ValueError("Adjacent supporting lines are parallel")
    inverse = np.linalg.inv(system)
    observations = _samples(views)
    cameras = [Point(v["center"]) for v in views]
    protected = [camera for camera in cameras if poly.covers(camera)]
    info["camera_misses"] = len(cameras) - len(protected)
    xy, offsets = points, np.zeros(len(points))
    for _ in range(5):
        delta, info["hits"] = _step(xy, tangent, normal, offsets, observations)
        if not info["hits"]:
            info["state"] = "no_visible_rays"
            break
        for fraction in (1.0, 0.5, 0.25, 0.125):
            x = offsets + fraction * delta
            rhs = np.stack((np.roll(x, 1), x), axis=1)
            trial = points + np.einsum("ijk,ik->ij", inverse, rhs)
            if (np.sum((np.roll(trial, -1, axis=0) - trial) * tangent, axis=1) < 1.0e-7).any():
                continue
            candidate = Polygon(trial)
            if (
                candidate.is_valid
                and candidate.area > 1.0e-8
                and candidate.exterior.is_ccw == poly.exterior.is_ccw
                and all(candidate.covers(camera) for camera in protected)
            ):
                xy, offsets = trial, x
                info["steps"] += 1
                break
        else:
            info.update(state="rejected", rejected=1)
            break
    return xy


def local5(base, views):
    """Preserve keys, camera visibility and initial orientation without reading GT.

    Singles and pre-existing failures pass through untouched. Multi-view results
    carry local5 diagnostics. A rejected step leaves the last valid ring intact.
    """
    predictions = dict(base)
    for room, record in base.items():
        if record.get("single") or record.get("status") != "ok":
            continue
        seen = views.get(room, ())
        info = dict(state="ok", steps=0, hits=0, rejected=0, camera_misses=0)
        out = predictions[room] = dict(record, local5=info)
        if len(seen) < 2:
            info["state"] = "insufficient_views"
            continue
        try:
            points = np.asarray(record["xy"], float)
            if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
                raise ValueError("Invalid ring")
            closed = len(points) > 1 and np.array_equal(points[0], points[-1])
            xy = _fit(points[:-1] if closed else points, seen, info)
            out["xy"] = (np.vstack([xy, xy[0]]) if closed else xy).tolist()
        except (ValueError, np.linalg.LinAlgError) as error:
            info.update(state="invalid_input", reason=str(error), rejected=1)
    return predictions
