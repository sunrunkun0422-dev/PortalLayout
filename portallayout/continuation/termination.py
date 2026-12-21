"""Generate a new radial endpoint from other cameras' short, stable wall fragments."""
import numpy as np

from portallayout.continuation import verify
from portallayout.continuation.inputs import public

AGREEMENT = 0.25
GAP = 0.5
MIN_BASELINE = 0.05
OPEN = 0.47
POLICIES = ("open", "nogate", "shift")


def _cross(x, y):
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def _intersections(center, rays, start, step):
    """Positive distances to first finite segment. Discard parallel and collinear cases."""
    if not len(start):
        return np.full(len(rays), np.inf)
    rel = start - center
    cross = _cross(rays[:, None], step)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = _cross(rel, step) / cross
        a = _cross(rel, rays[:, None]) / cross
    valid = (abs(cross) > 1e-9) & (a >= -1e-8) & (a <= 1 + 1e-8) & (d > 0.05)
    return np.where(valid, d, np.inf).min(axis=1)


def _fragments(obs):
    near, far = obs["near"], obs["far"]
    valid = (np.abs(near - far) <= AGREEMENT) & (np.minimum(near, far) > 0.05)
    points = obs["centers"][:, None] + obs["rays"] * ((near + far) / 2)[..., None]
    step = np.roll(points, -1, axis=1) - points
    keep = valid & np.roll(valid, -1, axis=1) & (np.linalg.norm(step, axis=-1) <= GAP)
    return [(p[k], s[k]) for p, s, k in zip(points, step, keep)]


def hypotheses(obs):
    """Each non-source camera contributes at most its first positive hit."""
    centers, rays = obs["centers"], obs["rays"]
    near, far, depth = obs["near"], obs["far"], obs["depth"]
    fragments = _fragments(obs)
    third = np.full_like(near, np.nan, dtype=float)
    for i, center in enumerate(centers):
        ix = np.flatnonzero(far[i] - near[i] >= GAP)
        if len(ix) == 0:
            continue
        hits = [_intersections(center, rays[i, ix], p, step)
                for j, (p, step) in enumerate(fragments)
                if np.linalg.norm(centers[j] - center) >= MIN_BASELINE]
        if len(hits) < 2:
            continue
        ordered = np.sort(hits, axis=0)
        supported = (np.isfinite(ordered[1:]) &
                     (ordered[1:] <= ordered[:-1] + AGREEMENT))
        index = np.argmax(supported, axis=0)
        pair = (ordered[index, np.arange(len(ix))] +
                ordered[index + 1, np.arange(len(ix))]) / 2
        consistent = (supported.any(axis=0) & (pair >= near[i, ix] + AGREEMENT)
                      & (np.abs(pair - far[i, ix]) >= AGREEMENT)
                      & (np.abs(pair - depth[i, ix]) >= AGREEMENT))
        third[i, ix[consistent]] = pair[consistent]
    view, col = np.where(np.isfinite(third))
    if len(col):
        points = centers[view] + rays[view, col] * near[view, col, None]
        _, pass_near = verify.votes(obs, points, view)
        points = centers[view] + rays[view, col] * third[view, col, None]
        _, pass_third = verify.votes(obs, points, view)
        rejected = (pass_near < 1) | (pass_third > 0)
        third[view[rejected], col[rejected]] = np.nan
    return third


def adoption(third, prob, policy):
    keep = np.isfinite(third)
    if policy == "open":
        keep &= prob >= OPEN
    elif policy == "shift":
        keep &= np.roll(prob, prob.shape[1] // 4, axis=1) >= OPEN
    elif policy != "nogate":
        raise ValueError("Unknown third endpoint policy")
    return keep & (np.roll(keep, 1, axis=1) | np.roll(keep, -1, axis=1))


def _offsets(sample, depth, score_depth, mask, winner):
    """Match the offset-1 and offset-3 proposals and objective of whole_pair."""
    candidates = [winner]
    for phase in (1, 3):
        ix = slice(phase, None, 4)
        thin = {k: v if k in ("centers", "ceiling") else v[:, ix] for k, v in sample.items()}
        candidates.append(verify.geometry.solve(thin, "T2", depth[:, ix]))
    costs = [verify.cost(c, sample, score_depth, mask) for c in candidates]
    best = int(np.argmin(costs))
    return candidates[best], {
        "selected": ("adaptive", "phase1", "phase3")[best],
        "finalist_count": len(candidates),
        "failures": [p.get("reason") for p in candidates if p["status"] != "ok"],
        "costs": [float(x) if np.isfinite(x) else None for x in costs],
    }


def predict(obs):
    """No room metadata, annotation or labels enter this procedure."""
    sample = public(obs)
    depth = obs["depth"]
    variants, corrected, audit, _ = verify.variants(sample, depth, minimum=1, include_review=False)
    mask = corrected != depth
    base, winner = variants["base"], variants["adaptive"]
    trunk = len(audit["costs"]) or 1
    third = hypotheses(obs)
    results = {"fusion": (base, {"solves": 1}), "adaptive": (
        winner, {"solves": trunk, "selected": audit["choice"]})}
    depths = {"fusion": depth}
    for policy in ("fusion",) + POLICIES:
        keep = (adoption(third, sample["prob"], policy) if policy != "fusion"
                else np.zeros_like(depth, dtype=bool))
        if policy != "fusion":
            depths[policy] = np.where(keep, third, depth).astype(depth.dtype)
            results[policy] = (verify.geometry.solve(sample, "T2", depths[policy]),
                               {"solves": 1, "changed_rays": int(keep.sum())})
        name = "matched" if policy == "fusion" else "matched_" + policy
        # Existing near-wall verification takes precedence for all matched runs.
        eligible = keep & ~mask
        updated = np.where(eligible, third, corrected).astype(corrected.dtype)
        if winner["status"] != "ok":
            results[name] = (winner, {"solves": trunk, "selected": "failed"})
            continue
        pred, meta = _offsets(sample, updated, depth, mask, winner)
        meta.update(solves=trunk + 2, changed_rays=int(eligible[:, 1::2].sum()))
        results[name] = (pred, meta)
    return results, depths, third
