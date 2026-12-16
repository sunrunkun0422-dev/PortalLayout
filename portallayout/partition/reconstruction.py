"""Fit whole and partitioned rooms from pose and frozen RGB predictions.

All geometry is metric world XY. Depth is frozen fusion output for the given
seed before ray verification. Gain targets are IoU differences in [-1, 1].
Callers supply disjoint out-of-fold training and calibration records.
"""
from functools import lru_cache

import numpy as np
from shapely.errors import ShapelyError
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from portallayout.continuation import verify
from portallayout.continuation.inputs import SEEDS, old, public, windows
from portallayout.continuation.reprojection import first_hits


# Frozen in experiments/spatial_continuation/runs/frozen/gate.json.
MINIMUM = 1
GRID = (0., .005, .01, .025, .05, .10)
FIT_ERRORS = (ValueError, FloatingPointError, np.linalg.LinAlgError, ShapelyError)


def observation(cache, seed):
    """Select exactly the public prediction fields for one frozen fusion run."""
    if seed not in SEEDS or int(cache.get("depth_seed", seed)) != seed:
        raise ValueError("Missing or mismatched frozen depth seed")
    key = "depth_%d" % seed
    if key not in cache and any("depth_%d" % s in cache for s in SEEDS):
        raise ValueError("Incomplete multi-seed cache")
    depth = np.asarray(cache[key if key in cache else "depth"])
    return dict(public(cache), depth=depth, depth_seed=seed)


def _input(obs, seed):
    sample = observation(obs, seed)
    return public(sample), sample["depth"]


def _geometry_call(fn, *args, **kwargs):
    """Convert the frozen radial fitter's unhandled GEOS shape into a fit failure."""
    try:
        return fn(*args, **kwargs)
    except AttributeError as exc:
        # Shapely 1.8 can return a one-component MultiPolygon. The historic
        # initializer assumes an exterior even when the container has none.
        if "'MultiPolygon' object has no attribute 'exterior'" not in str(exc):
            raise
        raise ValueError("unsupported_multipolygon_initialization") from exc


def _whole(obs, seed, matched):
    sample, depth = _input(obs, seed)
    if len(depth) < 2:
        return None, None
    try:
        variants, corrected, _, _ = _geometry_call(verify.variants,
            sample, depth, minimum=MINIMUM, include_review=False)
        winner = variants["adaptive"]
        if winner["status"] != "ok":
            return None, None
        baseline = Polygon(winner["polygon"])
    except FIT_ERRORS:
        return None, None
    if not matched:
        return baseline, None
    # Match the number of local solves, without assuming identical runtimes.
    # Use stride-four offsets omitted by the adaptive candidate pool.
    candidates = [winner]
    for offset in (1, 3):
        cols = slice(offset, None, 4)
        thin = {k: v if k in ("centers", "ceiling") else v[:, cols]
                for k, v in sample.items()}
        try:
            candidates.append(_geometry_call(verify.geometry.solve, thin, "T2", corrected[:, cols]))
        except FIT_ERRORS:
            continue
    mask = corrected != depth
    best = min(candidates, key=lambda p: verify.cost(p, sample, depth, mask))
    return baseline, Polygon(best["polygon"])


def whole(obs, seed):
    """Reproduce the frozen adaptive whole-room baseline."""
    return _whole(obs, seed, False)[0]


def whole_pair(obs, seed):
    """Return adaptive and solve-count-matched baselines in one pass."""
    return _whole(obs, seed, True)


def matched_whole(obs, seed):
    return whole_pair(obs, seed)[1]


def distance_groups(obs):
    """Constrained two-medoids using only camera XY.

    For four views this minimizes the summed pair distances, as in the
    previous four-panorama study. Fewer than four views remain ineligible.
    """
    centers = np.asarray(obs["centers"], dtype=float)
    n = len(centers)
    result = np.zeros(n, dtype=int)
    if n < 4:
        return result
    d = np.linalg.norm(centers[:, None] - centers, axis=-1)
    if n == 4:
        pairs = [(1, 2, 3), (2, 1, 3), (3, 1, 2)]
        _, a, b = min(pairs, key=lambda p: d[0, p[0]] + d[p[1], p[2]])
        result[[a, b]] = 1
        return result
    # Assign all but the medoids by increasing cost difference, with at
    # least one additional camera per medoid. Ties follow input view order.
    best = np.inf
    for i, j in zip(*np.triu_indices(n, 1)):
        remaining = np.delete(np.arange(n), [i, j])
        delta = d[i, remaining] - d[j, remaining]
        count = int(np.clip(np.count_nonzero(delta < 0.), 1, n - 3))
        labels = np.ones(n, dtype=int)
        labels[i] = 0
        labels[remaining[np.argsort(delta, kind="stable")[:count]]] = 0
        cost = d[[i, j]][labels, np.arange(n)].sum()
        if cost < best:
            best, result = cost, labels
    return result ^ result[0]


@lru_cache(maxsize=len(SEEDS))
def _frozen(seed):
    from experiments.polylayout_continuation import evaluate

    name = old.experiment_name("T2", seed)
    evaluate.frozen_models(old.ROOT, [name])
    return evaluate.load_model(old.ROOT, name, "cpu")


def _group_depth(sample, seed):
    """Run only assigned stations through the frozen 2–4-view fusion model."""
    from experiments.polylayout_continuation.train import predict

    items = [{k: sample[k][idx] for k in old.INPUTS} for idx in windows(sample)]
    data = old.to_tensors(items, old.INPUTS, "cpu")
    depths, _ = predict(_frozen(seed), data, 32)
    return depths[0] if len(items) == 1 else depths[:, 0]


def _local_depth(sample, depth, segment):
    """Stop supported through-rays at the virtual opening for local wall fits."""
    corrected, _, _ = verify.verify(sample, depth, minimum=MINIMUM)
    if segment is None:
        return corrected, 0, 0
    # Reuse radial._prepare_rays visibility tests at all columns. The observed
    # far surface must lie beyond the finite opening.
    hits = verify.radial._segment_hits(
        sample["centers"][:, None], sample["rays"], segment)
    near, far = sample["near"], sample["far"]
    through = np.isfinite(hits) & (far > hits + .15) & (far > near + .12)
    through &= sample["opening_mask"] | (np.abs(near - hits) < np.maximum(.30, .16 * hits))
    through &= corrected > hits + 1e-6
    visible = np.isfinite(hits) & (hits <= np.maximum(far, corrected) + .15)
    return np.where(through, hits, corrected), int(through.sum()), int(visible.sum())


def split(obs, seed, membership, endpoints, refusion=False):
    """Return two local rooms' union and JSON-safe diagnostics.

    Supply endpoints=None for the explicit grouping-only control. Failed
    splits always return None and a reason. The caller handles fallback.
    """
    sample, depth = _input(obs, seed)
    labels = np.asarray(membership)
    stats = dict(status="rejected", reason=None, overlap=None, components=None,
                 polygons=[], counts=[], through_rays=0, visible_rays=0,
                 refusion=bool(refusion), segment_length=None)

    def reject(reason):
        stats["reason"] = reason
        return None, stats

    if labels.shape != (len(depth),) or not np.isin(labels, (0, 1)).all():
        return reject("invalid_membership")
    groups = [np.flatnonzero(labels == k) for k in (0, 1)]
    stats["counts"] = list(map(len, groups))
    if any(len(np.unique(sample["centers"][g], axis=0)) < 2 for g in groups):
        return reject("insufficient_distinct_centers")
    segment = None
    if endpoints is not None:
        segment = np.asarray(endpoints, dtype=float)
        if segment.shape != (2, 2) or not np.isfinite(segment).all():
            return reject("invalid_endpoints")
        if tuple(segment[1]) < tuple(segment[0]):
            segment = segment[::-1]
        stats["segment_length"] = float(np.linalg.norm(segment[1] - segment[0]))
        if stats["segment_length"] < .05:
            return reject("degenerate_segment")
    parts = []
    for g in groups:
        local = {k: v[g] for k, v in sample.items()}
        ranges = _group_depth(local, seed) if refusion else depth[g]
        try:
            target, through, visible = _local_depth(local, ranges, segment)
            stats["through_rays"] += through
            stats["visible_rays"] += visible
            pred = _geometry_call(verify.geometry.solve, local, "T2", target)
            if pred["status"] != "ok":
                stats["detail"] = pred.get("reason")
                return reject("local_fit_failed")
            poly = Polygon(pred["polygon"])
            if not poly.is_valid or poly.area <= .01:
                return reject("invalid_local_polygon")
            if not all(poly.covers(Point(c)) for c in local["centers"]):
                return reject("camera_outside")
            parts.append(poly)
            stats["polygons"].append(pred["polygon"])
        except FIT_ERRORS as exc:
            stats["detail"] = str(exc)
            return reject("local_fit_failed")
    if segment is not None and not stats["visible_rays"]:
        return reject("unobserved_segment")
    try:
        merged = unary_union(parts)
        if merged.is_empty or not merged.is_valid:
            return reject("invalid_union")
        stats.update(status="ok", overlap=float(parts[0].intersection(parts[1]).area),
                     components=len(getattr(merged, "geoms", [merged])))
        return merged, stats
    except ShapelyError as exc:
        stats["detail"] = str(exc)
        return reject("invalid_union")


def _residuals(obs, geometry):
    rings = [ring for p in getattr(geometry, "geoms", [geometry])
             for ring in (p.exterior, *p.interiors)]
    hits = np.minimum.reduce([first_hits(obs, list(r.coords)[:-1]) for r in rings])
    err = hits - obs["depth"]
    return [float(np.minimum(abs(err), 1.).mean()), float((err < -.5).mean()),
            float((err > .5).mean()), sum(len(r.coords) - 1 for r in rings)]


def gain_features(obs, baseline, candidate, stats, membership,
                  camera_confidence=None, mask_confidence=None):
    """Permutation-invariant descriptors. Supply selected probabilities in [0,1]."""
    if baseline is None or candidate is None or stats["status"] != "ok":
        return None
    labels = np.asarray(membership)
    centers = obs["centers"]
    g = [centers[labels == k] for k in (0, 1)]
    spread = min(np.linalg.norm(x[:, None] - x, axis=-1).max() for x in g)

    def confidence(x):
        return float(np.mean(x)) if x is not None else 0.

    scale = np.sqrt(baseline.area)
    values = [
        confidence(camera_confidence), confidence(mask_confidence),
        len(labels), min(map(len, g)) / len(labels),
        float(spread / scale),
        float(np.linalg.norm(g[0].mean(0) - g[1].mean(0)) / scale),
        (stats["segment_length"] or 0.) / scale,
        stats["through_rays"] / obs["depth"].size,
        stats["visible_rays"] / obs["depth"].size,
        stats["overlap"] / candidate.area, stats["components"],
        candidate.area / baseline.area,
        candidate.symmetric_difference(baseline).area / baseline.area,
        *_residuals(obs, baseline), *_residuals(obs, candidate)
    ]
    return values if np.isfinite(values).all() else None


def fit_gain(X, y, homes=None):
    """Fixed ridge regression on valid OOF paired differences, weighted by home."""
    if len(X) != len(y) or (homes is not None and len(homes) != len(y)):
        raise ValueError("Misaligned gain rows")
    valid = [i for i, (x, v) in enumerate(zip(X, y))
             if x is not None and v is not None and np.isfinite(v) and np.isfinite(x).all()]
    keys = np.asarray([homes[i] if homes is not None else i for i in valid])
    houses, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    info = dict(n=len(valid), houses=len(houses), total=len(X))
    if len(houses) < 3:
        return dict(info, status="insufficient_training")
    x = np.asarray([X[i] for i in valid], dtype=float)
    target = np.asarray([y[i] for i in valid], dtype=float)
    if x.ndim != 2 or np.any(abs(target) > 1.):
        raise ValueError("Expected matrix of descriptors and IoU fractions")
    weights = 1. / counts[inverse]
    center = np.average(x, axis=0, weights=weights)
    std = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights))
    std[std < 1e-6] = 1.
    z = (x - center) / std
    offset = float(np.average(target, weights=weights))
    ridge = 10.
    beta = np.linalg.solve(z.T @ (z * weights[:, None]) + ridge * np.eye(z.shape[1]),
                           z.T @ ((target - offset) * weights))
    return dict(info, status="ok", mean=center.tolist(), scale=std.tolist(),
                offset=offset, coefficients=beta.tolist(), ridge=ridge)


def predict_gain(model, x):
    if model["status"] != "ok" or x is None or not np.isfinite(x).all():
        return None
    z = (np.asarray(x) - model["mean"]) / model["scale"]
    return float(np.clip(z @ model["coefficients"] + model["offset"], -1., 1.))


def calibrate_gain(predictions, gains, homes):
    """Threshold using calibration homes only. Rejected splits leave IoU unchanged.

    Require acceptance in at least three homes and positive aggregate effect
    after removing any one home to avoid selecting based on a single outlier.
    """
    if len(predictions) != len(gains) or len(predictions) != len(homes):
        raise ValueError("Misaligned calibration rows")
    p, g = np.asarray(predictions, float), np.asarray(gains, float)
    houses, inverse, counts = np.unique(homes, return_inverse=True, return_counts=True)
    grid = []
    for threshold in GRID:
        active = np.isfinite(p) & (p > threshold)
        missing = int((active & ~np.isfinite(g)).sum())
        accepted = len(np.unique(inverse[active]))
        delta = np.bincount(inverse, np.where(active & np.isfinite(g), g, 0.),
                            minlength=len(houses)) / counts
        feasible = not missing and accepted >= 3 and delta.sum() > delta.max()
        grid.append(dict(threshold=threshold, accepted=int(active.sum()), homes=accepted,
                         missing=missing, feasible=bool(feasible),
                         effect=float(delta.mean()) if len(delta) and not missing else None))
    ok = [r for r in grid if r["feasible"]]
    selected = max(ok, key=lambda r: r["effect"]) if ok else None
    return dict(status="ok" if selected else "calibration_infeasible",
                threshold=selected["threshold"] if selected else None,
                rows=len(p), houses=len(houses), grid=grid)


def should_split(calibration, predicted):
    threshold = calibration["threshold"]
    return bool(threshold is not None and predicted is not None
                and np.isfinite(predicted) and predicted > threshold)
