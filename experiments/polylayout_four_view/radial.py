"""Fit posed 1D horizontal ranges to simple orthogonal room polygons in metric XY."""
import time

import numpy as np
from scipy.optimize import least_squares
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union


def _basis(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _segment_hits(center, rays, segment):
    v = segment[1] - segment[0]
    delta = segment[0] - center
    denom = _cross(rays, v)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = _cross(delta, v) / denom
        u = _cross(delta, rays) / denom
    return np.where((abs(denom) > 1e-9) & (u >= 0) & (u <= 1) & (dist > 0), dist, np.inf)


def _read(obs):
    c = np.asarray(obs["center"], dtype=float)
    rays = np.asarray(obs["rays"], dtype=float)
    depth = np.asarray(obs["enclosed"], dtype=float)
    far = np.asarray(obs["extended"], dtype=float)
    if c.shape != (2,) or rays.shape != (depth.size, 2) or depth.ndim != 1 or far.shape != depth.shape:
        raise ValueError("Incompatible radial array shapes")
    if not np.isfinite(c).all() or not np.isfinite(rays).all():
        raise ValueError("Nonfinite camera geometry")
    opening = np.zeros(len(depth), dtype=bool)
    if "opening_mask" in obs:
        opening = np.asarray(obs["opening_mask"], dtype=bool)
    else:
        intervals = obs.get("raw_intervals", [det["interval"] for det in obs.get("openings", [])])
        for i, j in intervals:
            opening[(np.arange((j-i) % len(depth)+1) + i) % len(depth)] = True
    if opening.shape != depth.shape:
        raise ValueError("Invalid opening mask")
    norms = np.linalg.norm(rays, axis=1)
    valid = (norms > 1e-6) & np.isfinite(depth) & (depth > 0)
    if valid.sum() < 8 or valid.mean() < .75:
        raise ValueError("Insufficient valid radial observations")
    far = np.where(np.isfinite(far) & (far > 0), far, depth)
    return dict(c=c, r=rays[valid]/norms[valid, None], near=depth[valid],
                far=far[valid], opening=opening[valid])


def _whole_depths(views):
    """Confirm an opening's far wall with a return from a second translated station."""
    updated = []
    for i, view in enumerate(views):
        open_ray = view["opening"]
        candidates = np.flatnonzero(open_ray & (view["far"] > view["near"]+.12))
        points = view["c"] + view["far"][candidates, None]*view["r"][candidates]
        supported = np.zeros(len(candidates), dtype=bool)
        for j, other in enumerate(views):
            if i == j or np.linalg.norm(other["c"]-view["c"]) < .05 or not len(points):
                continue
            delta = points-other["c"]
            dist = np.linalg.norm(delta, axis=1)
            similarity = (delta/np.maximum(dist[:, None], 1e-8)) @ other["r"].T
            cols = similarity.argmax(axis=1)
            tol = np.maximum(.25, .10*dist)
            support_near = (~other["opening"][cols]) & (abs(other["near"][cols]-dist) < tol)
            support_far = other["opening"][cols] & (abs(other["far"][cols]-dist) < tol)
            angular = similarity[np.arange(len(cols)), cols] >= np.cos(2*np.pi/len(other["r"]))
            supported |= angular & (support_near | support_far)
        confirmed = np.zeros(len(open_ray), dtype=bool)
        confirmed[candidates[supported]] = True
        # Without independent support, ambiguous opening columns are withheld from
        # the data objective. Cyclic interpolation serves only to initialize the hull.
        valid = ~open_ray | confirmed
        if valid.sum() < 8:
            raise ValueError("Too few independently supported exterior returns")
        target = np.where(confirmed, view["far"], view["near"])
        idx = np.arange(len(valid))
        target[~valid] = np.interp(idx[~valid], idx[valid], target[valid], period=len(valid))
        updated.append(dict(view, near=target, fit_mask=valid, confirmed_far=confirmed))
    return updated


def _axes(views):
    # Estimate orientation from neighbouring returns, discount depth jumps at occlusions.
    votes = []
    for v in views:
        xy = v["c"] + v["r"] * v["near"][:, None]
        span = max(1, len(xy)//64)
        edge = np.roll(xy, -span, axis=0) - xy
        length = np.linalg.norm(edge, axis=1)
        valid = (length > .02) & (length < max(.6, .32*np.median(v["near"])))
        if valid.any():
            direction = np.arctan2(edge[valid, 1], edge[valid, 0])
            votes.append(np.average(np.exp(4j * direction), weights=length[valid]))
    if not votes:
        raise ValueError("Insufficient support for local wall directions")
    return np.mean(votes)


def _ring(normals, offsets):
    # Each corner is the intersection of the previous and current axis-aligned lines.
    prev = np.roll(offsets, 1)
    return np.column_stack((np.where(normals == 0, offsets, prev),
                            np.where(normals == 1, offsets, prev)))


def _initial_shape(views, angle):
    rotation = _basis(angle)
    stars = []
    for v in views:
        xy = (v["c"] + v["r"] * v["near"][:, None]) @ rotation
        order = np.argsort(np.arctan2(v["r"][:, 1], v["r"][:, 0]))
        poly = Polygon(xy[order])
        if not poly.is_valid or poly.area <= 0:
            raise ValueError("Invalid initial visibility polygon")
        stars.append(poly)
    scale = np.median([np.median(v["near"]) for v in views])
    visible = unary_union(stars)
    components = len(getattr(visible, "geoms", [visible]))
    outline = visible
    if components > 1:
        # Known region membership supplies a connected outline prior. Use a
        # small local closing for near-touching observations before trying the
        # convex hull. Only measured depths enter the subsequent fit.
        for radius in (max(.10, .12*scale), max(.25, .30*scale)):
            joined = visible.buffer(radius, join_style=2).buffer(-radius, join_style=2)
            if joined.geom_type == "Polygon" and not joined.is_empty:
                outline = joined
                break
        else:
            outline = visible.convex_hull
    outline = Polygon(outline.exterior)
    support = dict(observed_components=components,
                   initial_unobserved_area_m2=outline.difference(visible).area)
    centers = [Point(v["c"] @ rotation) for v in views]
    # Simplify the observed topology first; group nearly co-linear consecutive edges.
    for fraction in (.025, .055, .10, .20):
        pts = np.asarray(orient(outline.simplify(max(.04, fraction*scale))).exterior.coords[:-1])
        edges = np.roll(pts, -1, axis=0) - pts
        normals = np.argmin(abs(edges), axis=1)
        change = np.flatnonzero(normals != np.roll(normals, 1))
        if len(change) < 4 or len(change) > 24:
            continue
        order = np.roll(np.arange(len(edges)), -int(change[0]))
        runs = np.split(order, np.flatnonzero(np.diff(normals[order])) + 1)
        mids = (pts + np.roll(pts, -1, axis=0)) / 2
        lengths = np.linalg.norm(edges, axis=1)
        dirs = np.array([normals[run[0]] for run in runs])
        offsets = np.array([np.average(mids[run, n], weights=lengths[run])
                            for run, n in zip(runs, dirs)])
        poly = Polygon(_ring(dirs, offsets))
        if poly.is_valid and poly.area > .01 and all(poly.covers(p) for p in centers):
            return dirs, offsets, support
    # A valid rectangle seeds the fit if the simplified boundary has unstable topology.
    x, y, u, v = outline.bounds
    return np.array([0, 1, 0, 1]), np.array([x, y, u, v]), support


def _cast(center, rays, xy, normals, offsets, after=0.):
    start, end = xy, np.roll(xy, -1, axis=0)
    n = np.arange(len(normals))
    denom = rays[:, normals]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (offsets-center[normals]) / denom
        pos = center[1-normals] + d*rays[:, 1-normals]
    lo = np.minimum(start[n, 1-normals], end[n, 1-normals]) - 1e-7
    hi = np.maximum(start[n, 1-normals], end[n, 1-normals]) + 1e-7
    valid = (abs(denom) > 1e-9) & (pos >= lo) & (pos <= hi) & (d > np.asarray(after).reshape(-1, 1)+1e-6)
    return np.min(np.where(valid, d, np.inf), axis=1)


def _closest(samples, ring):
    v = np.roll(ring, -1, axis=0)-ring
    delta = samples[:, None] - ring
    u = np.clip(np.sum(delta*v, axis=-1)/np.maximum(np.sum(v*v, axis=1), 1e-12), 0, 1)
    projected = ring + u[..., None]*v
    index = np.argmin(np.sum((samples[:, None]-projected)**2, axis=-1), axis=1)
    return projected[np.arange(len(samples)), index]


def _prepare_rays(views, groups, segment):
    batches = []
    for k, group in enumerate(groups):
        for i in group:
            v = views[i]
            # Uniformly subsample the ERP, giving each station similar solver weight.
            ids = np.unique(np.linspace(0, len(v["r"])-1, min(96, len(v["r"])), dtype=int))
            r, near, far = v["r"][ids], v["near"][ids], v["far"][ids]
            hits = np.full(len(ids), np.inf)
            through = np.zeros(len(ids), dtype=bool)
            if segment is not None:
                hits = _segment_hits(v["c"], r, segment)
                # The far observation must extend past the finite interface. A competing
                # closer opaque observation suppresses rays merely aligned by chance.
                through = np.isfinite(hits) & (far > hits + .15) & (far > near+.12)
                through &= (v["opening"][ids] | (abs(near - hits) < np.maximum(.30, .16*hits)))
            if "fit_mask" in v:
                keep = v["fit_mask"][ids]
                r, near, far, hits, through = r[keep], near[keep], far[keep], hits[keep], through[keep]
            batches.append((k, v["c"], r, near, far, hits, through))
    return batches


def _estimate(observations, groups, segment, shared_axis):
    views = [_read(o) for o in observations]
    if groups is None:
        groups = [list(range(len(views)))]
    elif isinstance(groups, dict):
        groups = list(groups.values())
    groups = [list(g) for g in groups]
    indices = [i for g in groups for i in g]
    if len(groups) not in (1, 2) or sorted(indices) != list(range(len(views))):
        raise ValueError("Groups must partition the input into one or two regions")
    if any(len({tuple(views[i]["c"]) for i in g}) < 2 for g in groups):
        raise ValueError("Each region requires at least two distinct centers")
    if segment is not None:
        segment = np.asarray(segment, dtype=float)
        if (len(groups) != 2 or segment.shape != (2, 2) or not np.isfinite(segment).all()
                or np.linalg.norm(segment[1]-segment[0]) < .05):
            raise ValueError("A split needs a finite nondegenerate interface")
    if len(groups) == 1:
        views = _whole_depths(views)
    selected = [[views[i] for i in g] for g in groups]
    votes = [_axes(v) for v in selected]
    share_requested = bool(shared_axis)
    angular_difference = abs(np.rad2deg(np.angle(votes[0]*np.conj(votes[-1]))))/4.
    # Fourfold angular concentration ranges from 0 to 1. Compare local axes
    # modulo 90 degrees before letting either region influence the other.
    shared_axis = (share_requested and len(groups) == 2 and min(abs(v) for v in votes) >= .35
                   and angular_difference <= 10.)
    angles = np.angle([np.sum(votes)] if shared_axis else votes) / 4
    ai = np.zeros(len(groups), dtype=int) if shared_axis else np.arange(len(groups))
    initial = [_initial_shape(v, angles[a]) for v, a in zip(selected, ai)]
    offsets = np.concatenate([off for _, off, _ in initial])
    ends = np.cumsum([len(off) for _, off, _ in initial])[:-1]
    x0 = np.r_[angles, offsets]
    n_angles = len(angles)
    motions = np.array([np.median(v["near"]) for v in views])
    max_shift = max(.4, .5*np.median(motions))
    bound = np.r_[np.full(n_angles, np.deg2rad(12)), np.full(len(offsets), max_shift)]
    batches = _prepare_rays(views, groups, segment)
    cap = 3 * max(np.max(v["near"]) for v in views) + max_shift
    if segment is not None:
        samples = np.linspace(*segment, 3)

    def layout(x):
        result = []
        for a, (n, _, _), off in zip(ai, initial, np.split(x[n_angles:], ends)):
            result.append((_basis(x[a]), _ring(n, off), n, off))
        return result

    def residual(x):
        spec = layout(x)
        errors = []
        for k, c, rays, near, far, hits, through in batches:
            rot, xy, n, off = spec[k]
            depth = _cast(c @ rot, rays @ rot, xy, n, off)
            predicted = np.minimum(depth, cap)
            target = near.copy()
            if through.any():
                rot2, xy2, n2, off2 = spec[1-k]
                h = hits[through]
                # Crossing the virtual opening gives the first physical occluder in
                # the other region. Ignore its entry wall in a narrow interface band.
                beyond = _cast(c @ rot2, rays[through] @ rot2, xy2, n2, off2, h+.10)
                use = depth[through] >= h-.28
                predicted[through] = np.where(use, np.minimum(beyond, cap), predicted[through])
                target[through] = far[through]
            errors.append((predicted-target)/np.sqrt(len(near)/64.))
        if segment is not None:
            projected = [_closest(samples, xy @ rot.T) for rot, xy, n, off in spec]
            for p in projected:
                errors.append(.8*(p-samples).ravel())
            errors.append(.8*(projected[0]-projected[1]).ravel())
        errors.append(.15*(x[n_angles:]-offsets))
        errors.append(.1*(x[:n_angles]-angles))
        return np.concatenate(errors)

    # Iterations can cross a topology change. Retain a valid initial hypothesis
    # when the proposed offsets intersect or move a camera outside its region.
    sol = least_squares(residual, x0, bounds=(x0-bound, x0+bound), loss="soft_l1",
                        f_scale=.20, max_nfev=18, ftol=2e-3, xtol=2e-3)
    best = None
    for step in (1., .5, .25, 0.):
        x = x0 + step*(sol.x-x0)
        polys = [Polygon(xy @ rot.T) for rot, xy, n, off in layout(x)]
        if not all(p.is_valid and p.area > .01 and all(p.buffer(1e-6).covers(Point(v["c"]))
                   for v in vv) for p, vv in zip(polys, selected)):
            continue
        e = residual(x)
        cost = float(np.sum(np.sqrt(1+(e/.20)**2)-1))
        if best is None or cost < best[0]:
            best = cost, polys, x
    if best is None:
        raise ValueError("Radial fit has no valid polygon containing all assigned centers")
    cost, polys, x = best
    parts = []
    for group, polygon in zip(groups, polys):
        ceiling = [observations[i].get("ceiling_m") for i in group]
        ceiling = [float(h) for h in ceiling if h is not None and np.isfinite(h) and h > 0]
        h = float(np.median(ceiling)) if ceiling else None
        parts.append(dict(polygon=np.asarray(orient(polygon).exterior.coords[:-1]).tolist(),
                          floor_m=0., ceiling_m=h, height_m=h))
    result = dict(status="ok", polygons=[p["polygon"] for p in parts], parts=parts,
                  floor_m=0., ceiling_m=None, height_m=None, diagnostics=dict(
                      shared_axis=bool(shared_axis), shared_axis_requested=share_requested,
                      axis_disagreement_deg=float(angular_difference),
                      orient_concentration=[float(abs(v)) for v in votes],
                      axes_deg=np.rad2deg(x[ai]).tolist(),
                      objective=cost, function_evaluations=sol.nfev,
                      initialization_support=[info for _, _, info in initial],
                      confirmed_whole_far_rays=sum(int(v["confirmed_far"].sum()) for v in views
                                                   if "confirmed_far" in v),
                      withheld_whole_rays=sum(int((~v["fit_mask"]).sum()) for v in views
                                             if "fit_mask" in v),
                      through_rays=sum(int(b[-1].sum()) for b in batches),
                      fitted_rays=sum(len(b[2]) for b in batches),
                      components=len(getattr(unary_union(polys), "geoms", [1]))))
    if len(parts) == 1:
        result.update(parts[0])
    return result


def estimate(observations, groups=None, segment=None, shared_axis=False):
    """Return ordered region polygons, status and fit diagnostics. All inputs are metric."""
    start = time.monotonic()
    try:
        result = _estimate(observations, groups, segment, shared_axis)
    except (ValueError, KeyError, TypeError, IndexError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result = dict(status="radial_failed", reason=str(exc), polygons=[], parts=[])
    result["seconds"] = time.monotonic()-start
    return result
