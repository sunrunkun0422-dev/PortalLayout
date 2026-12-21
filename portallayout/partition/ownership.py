"""Finite-segment wall-point ownership for two local fits in metric XY.

Only public depth predictions, camera groups and a single finite segment enter
the solver. The same API is used with predicted and explicitly Oracle inputs.
"""
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from portallayout.continuation import verify
from portallayout.continuation.inputs import public
from portallayout.partition import reconstruction as backend


BEYOND_M = .15
SUPPORT_M = .25
UNCERTAIN_WEIGHT = .10


def assign(centers, rays, local_depth, membership, segment, policy="owned"):
    """Alter only unresolved returns behind the finite partition.

    A remote wall point is corroborated when the opposite group independently
    sees a return within SUPPORT_M without itself looking through this cut.
    Shared returns are retained in the opposite group's original observation.
    In the source group they support a virtual stop at the partition.
    """
    if policy not in ("owned", "hard"):
        raise ValueError("Expected hard or owned")
    hits = verify.radial._segment_hits(centers[:, None], rays, segment)
    through = (hits >= .05) & (local_depth > hits + BEYOND_M)
    points = centers[:, None] + rays * local_depth[..., None]
    confirmed = np.zeros_like(through)
    # Even a point just behind the segment must not confirm a crossing.
    direct = local_depth < hits
    for side in (0, 1):
        query = through & (membership[:, None] == side)
        witness = direct & (membership[:, None] != side)
        if query.any() and witness.any():
            distance, _ = cKDTree(points[witness]).query(points[query])
            confirmed[query] = distance <= SUPPORT_M
    stop = confirmed if policy == "owned" else through
    uncertain = through & ~stop
    depth = np.where(stop, hits, local_depth)
    weights = np.where(uncertain, UNCERTAIN_WEIGHT, 1.)
    return depth, weights, dict(unresolved=int(through.sum()), supported=int(confirmed.sum()),
                                stopped=int(stop.sum()), downweighted=int(uncertain.sum()))


def fit(obs, seed, membership, endpoints, policy):
    """Control and treatment have the same two-solve cap and fallback contract."""
    obs = backend.observation(obs, seed)
    if policy == "old":
        geometry, stats = backend.split(obs, seed, membership, endpoints)
        attempted_failure = stats["reason"] in {"local_fit_failed", "invalid_local_polygon", "camera_outside"}
        stats["extra_solves"] = len(stats["polygons"]) + int(attempted_failure)
        return geometry, stats

    stats = dict(status="rejected", reason=None, extra_solves=0, overlap=None, polygons=[],
                 through_rays=0, visible_rays=0)

    def reject(reason):
        stats["reason"] = reason
        return None, stats

    labels = np.asarray(membership)
    centers = obs["centers"]
    if labels.shape != (len(centers),) or not np.isin(labels, (0, 1)).all():
        return reject("invalid_membership")
    groups = [np.flatnonzero(labels == k) for k in (0, 1)]
    if any(len(np.unique(centers[g], axis=0)) < 2 for g in groups):
        return reject("insufficient_distinct_centers")
    edge = np.asarray(endpoints, dtype=float)
    if edge.shape != (2, 2) or not np.isfinite(edge).all():
        return reject("invalid_endpoints")
    if tuple(edge[1]) < tuple(edge[0]):
        edge = edge[::-1]
    if np.linalg.norm(edge[1] - edge[0]) < .05:
        return reject("degenerate_segment")
    locals_ = [{k: v[g] for k, v in public(obs).items()} for g in groups]
    ranges = np.empty_like(obs["depth"], dtype=float)
    polys = []
    try:
        for g, loc in zip(groups, locals_):
            ranges[g], through, visible = backend._local_depth(loc, obs["depth"][g], edge)
            stats["through_rays"] += through
            stats["visible_rays"] += visible
        target, weights, numbers = assign(centers, obs["rays"], ranges, labels, edge, policy)
        stats.update(numbers)
        for g, loc in zip(groups, locals_):
            stats["extra_solves"] += 1
            pred = backend._geometry_call(verify.geometry.solve, loc, "T2", target[g], weights[g])
            if pred["status"] != "ok":
                stats["detail"] = pred.get("reason")
                return reject("local_fit_failed")
            poly = Polygon(pred["polygon"])
            if not poly.is_valid or poly.area <= .01:
                return reject("invalid_local_polygon")
            if not all(poly.covers(Point(c)) for c in loc["centers"]):
                return reject("camera_outside")
            stats["polygons"].append(pred["polygon"])
            polys.append(poly)
    except backend.FIT_ERRORS as exc:
        stats["detail"] = str(exc)
        return reject("local_fit_failed")
    if not stats["visible_rays"]:
        return reject("unobserved_segment")
    try:
        merged = unary_union(polys)
        if merged.is_empty or not merged.is_valid:
            return reject("invalid_union")
        stats.update(status="ok", overlap=float(polys[0].intersection(polys[1]).area),
                     components=len(getattr(merged, "geoms", [merged])))
        return merged, stats
    except backend.ShapelyError:
        return reject("invalid_union")


def oracle_pair(room, ids):
    """Only labels and one native opening side, matching partition.data.targets."""
    graph = room["graph"]
    cuts = [c for c in graph["cuts"] if c["valid"] and len(c["edge_ids"]) == 1]
    if len(cuts) != 1 or sorted(map(len, cuts[0]["sides"])) != [1, 1]:
        raise ValueError("Expected a unique labelled two-part split")
    members = {part[0]: i for i, part in enumerate(cuts[0]["sides"])}
    edge_id = graph["pairs"][cuts[0]["edge_ids"][0]][0]
    edge = np.asarray(graph["side_openings"][edge_id]["xy"], dtype=np.float32)
    return [members[room["panos"][i]["region"]] for i in ids], edge.tolist()
