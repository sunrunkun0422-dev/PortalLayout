"""Equal-call room selection. Only observed rays and frozen partition predictions enter."""
from time import perf_counter

import numpy as np
from shapely.geometry import Polygon

from portallayout.continuation import verify
from portallayout.continuation.inputs import public
from portallayout.continuation.reprojection import first_hits
from portallayout.partition import inference, reconstruction as backend, unified
from portallayout.partition.selection_schedule import BASE, EXTRA, PHASES

# Policy, require one connected component, add passage residual.
ARMS = {
    "matched": ("whole", False, False), "matched_passage": ("whole", True, True),
    "unified": ("prior", False, False), "connected": ("prior", True, False),
    "passage": ("prior", False, True), "rescored": ("prior", True, True),
    "reserve": ("reserve", False, False), "reserve_connected": ("reserve", True, False),
    "reserve_rescored": ("reserve", True, True), "route": ("route", False, False),
    "route_connected": ("route", True, False), "hybrid": ("route", True, True),
}


def passage_mask(sample, corrected, pred):
    """Predicted rays crossing the finite partition with another adjacent ray.

    Count evidence per predicted camera group, not per half-plane. This is a
    prediction proxy, not a claim that the two groups see the same physical door.
    """
    labels = np.asarray(pred["membership"])
    edge = np.array(pred["endpoints"], dtype=float)
    empty = np.zeros_like(corrected, dtype=bool)
    if (min(pred["pixels"]) <= 0 or edge.shape != (2, 2) or not np.isfinite(edge).all()
            or np.linalg.norm(edge[1] - edge[0]) < .05
            or labels.shape != (len(corrected),) or not np.isin(labels, [0, 1]).all()):
        return empty, [0, 0]
    if tuple(edge[1]) < tuple(edge[0]):
        edge = edge[::-1]
    hits = verify.radial._segment_hits(sample["centers"][:, None], sample["rays"], edge)
    near, far = sample["near"], sample["far"]
    crossing = np.isfinite(hits) & (corrected > hits + .15)
    crossing &= (far > hits + .15) & (far > near + .12)
    crossing &= sample["opening_mask"] | (np.abs(near - hits) < np.maximum(.30, .16 * hits))
    crossing &= np.roll(crossing, 1, axis=1) | np.roll(crossing, -1, axis=1)
    counts = [int(crossing[labels == i].sum()) for i in (0, 1)]
    return (crossing if min(counts) else empty), counts


def passage_loss(shape, sample, corrected, crossing):
    if not crossing.any():
        return 0.
    hits = np.minimum.reduce([first_hits(sample, list(ring.coords)[:-1])
                              for part in getattr(shape, "geoms", [shape])
                              for ring in (part.exterior, *part.interiors)])
    if not np.isfinite(hits[crossing]).all():
        raise ValueError("No first intersection")
    return float(np.clip(corrected[crossing] - hits[crossing] - .10, 0., 1.).mean())


def plan(policy, triggered, supported, local_calls, drop):
    """List only the whole-room fits this arm may execute; charge failed attempts."""
    if policy not in ("whole", "prior", "reserve", "route") or local_calls not in (0, 1, 2):
        raise ValueError("Unexpected policy or local call count")
    attempt = policy not in ("whole", "route") or (policy == "route" and supported)
    c = local_calls if attempt else 0
    if policy in ("route", "reserve") and triggered:
        omit = drop[str(c)]
        if len(set(omit)) != c or not set(omit).issubset(BASE[1:]):
            raise ValueError("Bad removal schedule")
        names = tuple(k for k in BASE if k not in omit) + EXTRA
    else:
        names = (BASE if triggered else BASE[:1]) + EXTRA[:2-c]
    return names, c


def decide(pool, names, c, connected, passage):
    eligible = list(names) + (["split"] if c == 2 else [])
    scores = {}
    for name in eligible:
        item = pool[name]
        if item["cost"] is None or (connected and item["components"] != 1):
            continue
        scores[name] = item["cost"] + (.25 * item["passage"] if passage else 0.)
    winner = min(scores, key=scores.get) if scores else None
    return dict(choice=winner, cost=scores.get(winner), eligible=eligible, local_calls=c,
                calls=len(names)+c)


def _record(poly, cost, sample, corrected, crossing, reason=None):
    valid = cost is not None and np.isfinite(cost)
    return dict(wkt=poly.wkt if poly is not None else None,
                components=len(getattr(poly, "geoms", [poly])) if poly is not None else 0,
                cost=float(cost) if valid else None, reason=reason,
                passage=passage_loss(poly, sample, corrected, crossing) if valid else None)


def _fit(name, sample, depth, corrected, mask, base):
    if name in PHASES:
        return unified._extra(sample, depth, corrected, mask, *PHASES[name])
    if name == "base":
        result = base
    elif name == "discount":
        result = verify.geometry.solve(sample, "T2", depth, np.where(mask, .1, 1.))
    elif name == "fixed":
        result = verify.fixed_fit(sample, depth, corrected, base)
    elif name == "rebuilt":
        result = verify.geometry.solve(sample, "T2", corrected)
    else:
        raise ValueError("Unknown whole-room candidate")
    if result["status"] != "ok":
        return None, None, result.get("reason", "invalid_fit")
    return Polygon(result["polygon"]), verify.cost(result, sample, depth, mask), None


def predict(obs, seed, pred, drop, single=False):
    """Execute either just the primary method or the union of all control pools.

    The single path never fits a discarded whole candidate, and skips local
    inference entirely when the partition lacks bilateral ray support.
    """
    started = perf_counter()
    if int(obs["depth_seed"]) != seed:
        raise ValueError("Wrong depth seed")
    sample, depth = public(obs), obs["depth"]
    corrected, mask, _ = verify.verify(sample, depth, minimum=backend.MINIMUM)
    triggered = bool(mask.any())
    crossing, counts = passage_mask(sample, corrected, pred)
    supported = bool(crossing.any())
    with unified.count_fits(2) as local:
        if not single or supported:
            split, stats = inference.candidate(obs, seed, pred)
        else:
            split, stats = None, dict(reason="no_bilateral_crossing")
    names, _ = plan("route" if single else "whole", triggered, supported, len(local), drop)
    pool = {}
    with unified.count_fits(len(names)) as whole:
        base = verify.geometry.solve(sample, "T2", depth, np.ones_like(depth))
        for name in names:
            try:
                shape, cost, reason = _fit(name, sample, depth, corrected, mask, base)
            except backend.FIT_ERRORS as exc:
                shape, cost, reason = None, None, str(exc)
            pool[name] = _record(shape, cost, sample, corrected, crossing, reason)
    if len(whole) != len(names):
        raise RuntimeError("Unexpected fit count")
    if not single or supported:
        score = unified.union_cost(split, sample, depth, mask)
        pool["split"] = _record(split, score, sample, corrected, crossing, stats.get("reason"))
    arms = {}
    for key in (["hybrid"] if single else ARMS):
        policy, connected, passage = ARMS[key]
        keep, c = plan(policy, triggered, supported, len(local), drop)
        arms[key] = decide(pool, keep, c, connected, passage)
    budget = (8 if triggered else 1) + 2
    calls = len(local) + len(whole)
    if calls != (budget if single else budget + len(local)):
        raise RuntimeError("Budget mismatch")
    return dict(pool=pool, arms=arms, budget=budget, physical_calls=calls, crossing=counts,
                split_reason=stats.get("reason"), seconds=perf_counter()-started)
