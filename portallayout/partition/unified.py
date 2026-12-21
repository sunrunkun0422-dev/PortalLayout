"""Budgeted, label-free competition of whole-room fits and a predicted two-part union."""
import sys
from contextlib import contextmanager
from time import perf_counter

import numpy as np
from shapely.geometry import Point, Polygon

from portallayout.continuation import verify
from portallayout.continuation.inputs import public
from portallayout.continuation.reprojection import first_hits
from portallayout.partition import inference, reconstruction as backend


OFFSETS = ((4, 1), (4, 3), (3, 0), (3, 1))
ARMS = ("whole", "matched", "gate", "unified_no_fill", "unified", "matched4", "unified4")


@contextmanager
def count_fits(limit):
    """Trace entries, including rejected and failed fits, without modifying frozen modules.

    Workers use one Python thread per process. Restore any external profiler on exit.
    """
    entry = {verify.geometry.solve.__code__: "solve", verify.fixed_fit.__code__: "fixed"}
    calls = []
    previous = sys.getprofile()

    def record(frame, event, arg):
        if event == "call" and frame.f_code in entry:
            calls.append(entry[frame.f_code])
            if len(calls) > limit:
                raise RuntimeError("Fit budget exceeded")

    try:
        sys.setprofile(record)
        yield calls
    finally:
        sys.setprofile(previous)


def union_cost(shape, sample, depth, mask):
    """Extend verify.cost to unions with interior rings and disconnected components."""
    if (shape is None or shape.is_empty or not shape.is_valid or
            not all(shape.covers(Point(c)) for c in sample["centers"])):
        return None
    rings = [list(r.coords)[:-1] for p in getattr(shape, "geoms", [shape])
             for r in (p.exterior, *p.interiors)]
    distance = np.minimum.reduce([first_hits(sample, ring) for ring in rings])
    keep = ~mask
    if not np.isfinite(distance).all() or not keep.any():
        return None
    loss = np.minimum(abs(distance - depth), 1.)[keep].mean()
    free = np.clip(depth - distance - .1, 0., 1.)[keep].mean()
    evidence = np.minimum(abs(distance - sample["near"]), 1.)[mask].mean() if mask.any() else 0.
    return float(loss + .25 * free + .025 * evidence + .0005 * sum(map(len, rings)))


def _whole_cost(pred, sample, depth, mask):
    if pred["status"] != "ok":
        return None
    cost = verify.cost(pred, sample, depth, mask)
    return float(cost) if np.isfinite(cost) else None


def _extra(sample, depth, corrected, mask, stride, offset):
    sl = slice(offset, None, stride)
    thin = {k: v if k in ("centers", "ceiling") else v[:, sl] for k, v in sample.items()}
    try:
        fit = backend._geometry_call(verify.geometry.solve, thin, "T2", corrected[:, sl])
        cost = _whole_cost(fit, sample, depth, mask)
        if cost is None:
            return None, None, fit.get("reason") or "invalid_whole"
        return Polygon(fit["polygon"]), cost, None
    except backend.FIT_ERRORS as exc:
        return None, None, str(exc)


def choices(costs, base_calls, local_calls, gated):
    """Select only within each arm's own budget, regardless of work shared across arms."""
    if not 0 <= local_calls <= 2 or base_calls not in (1, 8):
        raise ValueError("Unexpected fit count")
    if (costs["split"] is not None or gated) and local_calls != 2:
        raise ValueError("Two local calls are required for a union")
    arms = {}

    def add(name, extra, union, force_gate=False):
        names = ["whole"] + ["extra%d" % j for j in range(extra)]
        if union:
            names.append("split")
        valid = [k for k in names if costs[k] is not None]
        winner = min(valid, key=costs.get) if valid else "whole"
        if force_gate:
            winner = "split" if gated else "whole"
        arms[name] = dict(choice=winner, calls=base_calls + extra + (local_calls if union else 0),
                          eligible=names, cost=costs[winner])

    add("whole", 0, False)
    add("gate", 0, True, True)
    add("unified_no_fill", 0, True)
    for suffix, budget in [("", 2), ("4", 4)]:
        add("matched" + suffix, budget, False)
        add("unified" + suffix, budget - local_calls, True)
    return arms


def predict(obs, seed, pred, gate):
    """All label-dependent work occurs downstream of this function."""
    begun = perf_counter()
    sample = public(obs)
    depth = obs["depth"]
    if int(obs["depth_seed"]) != seed:
        raise ValueError("Mismatched fusion seed")
    with count_fits(8) as base_calls:
        try:
            variants, corrected, audit, _ = backend._geometry_call(
                verify.variants, sample, depth, minimum=backend.MINIMUM, include_review=False)
            best = variants["adaptive"]
            mask = corrected != depth
            failure = None if best["status"] == "ok" else best.get("reason") or "base_failed"
        except backend.FIT_ERRORS as exc:
            failure = str(exc) or "base_failed"
    if failure:
        return dict(failure=failure, calls=len(base_calls), arms={
            name: dict(choice=None, calls=len(base_calls), wkt=None) for name in ARMS})
    shapes = {"whole": Polygon(best["polygon"])}
    costs = {"whole": _whole_cost(best, sample, depth, mask)}
    # The minimum over the frozen whole-room pool suffices for joint minimization.
    if audit["costs"] and costs["whole"] != audit["costs"][audit["choice"]]:
        raise ValueError("Inconsistent base cost")
    if int(mask.sum()) != audit["changed"]:
        raise ValueError("Unexpected verification mask")
    with count_fits(2) as local_calls:
        split, stats = inference.candidate(obs, seed, pred)
    shapes["split"] = split
    costs["split"] = union_cost(split, sample, depth, mask)
    x = inference.descriptors(obs, shapes["whole"], split, stats, pred)
    take, gate_info = inference.decide(split, stats, x, gate)
    failures = {}
    with count_fits(4) as extra_calls:
        for j, (stride, offset) in enumerate(OFFSETS):
            name = "extra%d" % j
            shapes[name], costs[name], reason = _extra(sample, depth, corrected, mask, stride, offset)
            if reason:
                failures[name] = reason
    if len(extra_calls) != 4:
        raise RuntimeError("Inconsistent additional fit count")
    arms = choices(costs, len(base_calls), len(local_calls), take is not None)
    for arm in arms.values():
        arm["wkt"] = shapes[arm["choice"]].wkt
    return dict(failure=None, base_choice=audit["choice"], base_costs=audit["costs"],
                verified_columns=audit["changed"], costs=costs, arms=arms,
                local_calls=len(local_calls), local_reason=stats.get("reason"),
                local_status=stats["status"], gate_reason=gate_info.get("reason"),
                calibration=gate["calibration"]["status"], extra_failures=failures,
                local_unscored=split is not None and costs["split"] is None,
                calls=len(base_calls) + len(local_calls) + len(extra_calls),
                seconds=perf_counter() - begun)
