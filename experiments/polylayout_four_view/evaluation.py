"""Room-level metric layout scoring, paired comparisons, and cut diagnostics."""
import atexit
import json
import math
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import GeometryCollection, LineString, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


METRICS = ("iou2d", "iou3d", "wall_recall", "worst_region_coverage")
_mesh_worker = None
_mesh_lock = threading.Lock()


def _close_mesh_worker():
    if _mesh_worker is not None and _mesh_worker.poll() is None:
        _mesh_worker.stdin.close()
        _mesh_worker.wait()


atexit.register(_close_mesh_worker)


def _score_meshes(meshes, gt, z):
    """The pinned Manifold3D wheel uses the PolyLayout Python 3.10 ABI."""
    global _mesh_worker
    task = dict(meshes=meshes, contours=[list(gt.exterior.coords), *[list(r.coords) for r in gt.interiors]], z=z)
    with _mesh_lock:
        if _mesh_worker is None or _mesh_worker.poll() is not None:
            project = Path(__file__).resolve().parents[2]
            command = [str(project.parent / "PolyLayout/.venv/bin/python"), "-u", __file__, "--mesh-worker"]
            _mesh_worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        _mesh_worker.stdin.write(json.dumps(task, allow_nan=False) + "\n")
        _mesh_worker.stdin.flush()
        reply = _mesh_worker.stdout.readline()
    if not reply:
        raise ValueError("mesh worker exited before returning a score")
    data = json.loads(reply)
    if "error" in data:
        raise ValueError(data["error"])
    return data["iou3d"]


def _serve_meshes():
    vendor = Path(__file__).resolve().parents[1] / "polylayout_gap_diagnosis/vendor/site"
    sys.path.insert(0, str(vendor))
    import manifold3d as m
    for line in sys.stdin:
        try:
            task = json.loads(line)
            floor, ceil = task["z"]
            gt = m.CrossSection(task["contours"], m.FillRule.EvenOdd).extrude(ceil-floor).translate((0., 0., floor))
            parts = [m.Manifold(m.Mesh(np.asarray(p["verts"], np.float32), np.asarray(p["faces"], np.uint32)))
                     for p in task["meshes"]]
            if any(s.status() != m.Error.NoError or s.volume() <= 0 for s in [gt, *parts]):
                raise ValueError("invalid or reversed mesh")
            merged = m.Manifold.batch_boolean(parts, m.OpType.Add)
            overlap = gt ^ merged
            if merged.status() != m.Error.NoError or overlap.status() != m.Error.NoError:
                raise ValueError("mesh Boolean failure")
            intersection = overlap.volume()
            result = dict(iou3d=intersection/(gt.volume() + merged.volume() - intersection))
        except (ValueError, RuntimeError, IndexError, KeyError, TypeError) as exc:
            result = dict(error=str(exc))
        print(json.dumps(result, allow_nan=False), flush=True)


def _polygon(spec):
    if isinstance(spec, BaseGeometry):
        geom = spec
    elif isinstance(spec, dict):
        if "type" in spec:
            geom = shape(spec)
        elif "polygons" in spec:
            geom = unary_union([_polygon(p) for p in spec["polygons"]])
        elif "polygon" in spec:
            if isinstance(spec["polygon"], dict):
                geom = _polygon(spec["polygon"])
            else:
                geom = Polygon(spec["polygon"], spec.get("holes", []))
        elif "footprint" in spec:
            geom = _polygon(spec["footprint"])
        elif "parts" in spec:
            geom = unary_union([_polygon(p) for p in spec["parts"]])
        else:
            raise ValueError("missing polygon")
    else:
        geom = Polygon(spec)
    if not geom.is_valid or (not geom.is_empty and geom.geom_type not in ("Polygon", "MultiPolygon")):
        raise ValueError("invalid planar polygon")
    return geom


def _z(spec):
    if not isinstance(spec, dict):
        return None
    lower = spec.get("floor_m", 0.)
    upper = spec.get("ceiling_m")
    if upper is None and spec.get("height_m") is not None and lower is not None:
        upper = lower + spec["height_m"]
    if lower is None or upper is None or not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        return None
    return lower, upper


def _iou3d(parts, gt, gt_z):
    if gt_z is None or not parts or any(z is None for _, z in parts):
        return None
    levels = sorted({v for _, z in parts for v in z} | set(gt_z))
    volume, overlap = 0., 0.
    for lo, hi in zip(levels, levels[1:]):
        active = [p for p, (bottom, top) in parts if bottom <= lo and hi <= top]
        if not active:
            continue
        cross = unary_union(active)
        volume += (hi - lo) * cross.area
        if gt_z[0] <= lo and hi <= gt_z[1]:
            overlap += (hi - lo) * cross.intersection(gt).area
    return overlap / (gt.area * (gt_z[1] - gt_z[0]) + volume - overlap)


def _walls(reference, prediction):
    """Fraction of GT XY wall segments with >90% of samples within 0.25m."""
    hits = total = 0
    pieces = [reference] if reference.geom_type == "Polygon" else reference.geoms
    for p in pieces:
        for ring in [p.exterior, *p.interiors]:
            for a, b in zip(ring.coords, list(ring.coords)[1:]):
                wall = LineString([a, b])
                if wall.length <= 1e-8:
                    continue
                total += 1
                if not prediction.is_empty:
                    n = max(1, math.ceil(wall.length / .25))
                    close = sum(prediction.distance(wall.interpolate((i + .5) / n, normalized=True)) < .25
                                for i in range(n))
                    hits += close > .9 * n
    return hits, total


def evaluate(prediction, truth):
    """Return fractions in [0,1]; missing geometry/GT remains unscored.

    An explicit successful empty prediction has IoU/recall zero. Multi-component
    heights are evaluated as the union of prisms by exact horizontal slabs.
    For PolyLayout predicted meshes, 3D Boolean operations retain inclined caps.
    """
    out = {k: None for k in METRICS}
    out.update(walls_hit=None, walls_total=None, regions_scored=0,
               gt2d=False, gt3d=False, score_status="missing_gt")
    if not truth or truth.get("polygon") is None:
        return out
    try:
        gt = _polygon(truth)
    except (ValueError, TypeError):
        return out
    if gt.is_empty or gt.area <= 0:
        return out
    gt_z = _z(truth)
    out.update(gt2d=True, gt3d=gt_z is not None, score_status="missing_prediction")
    if prediction is None:
        return out
    if isinstance(prediction, dict) and prediction.get("status", "ok") not in ("ok", "empty", "empty_prediction"):
        out["score_status"] = str(prediction["status"])
        return out
    try:
        predicted = _polygon(prediction)
        specs = prediction.get("parts") if isinstance(prediction, dict) else None
        parts = [(_polygon(s), _z(s)) for s in specs] if specs else [(predicted, _z(prediction))]
    except (ValueError, TypeError):
        out["score_status"] = "invalid_prediction"
        return out
    intersection = predicted.intersection(gt).area
    out["iou2d"] = intersection / (predicted.area + gt.area - intersection)
    specs = specs or [prediction]
    meshes = [s.get("mesh") for s in specs if isinstance(s, dict) and s.get("mesh") is not None]
    if meshes and gt_z is not None:
        try:
            if len(meshes) != len(parts):
                raise ValueError("incomplete predicted mesh set")
            out["iou3d"] = _score_meshes(meshes, gt, gt_z)
        except (ValueError, OSError) as exc:
            out["score3d_error"] = str(exc)
        out["mode3d"] = "mesh_boolean"
    else:
        out["iou3d"] = (0. if predicted.is_empty and gt_z is not None else _iou3d(parts, gt, gt_z))
        out["mode3d"] = "prism_union"
    boundary = GeometryCollection() if predicted.is_empty else predicted.boundary
    hits, total = _walls(gt, boundary)
    out.update(walls_hit=hits, walls_total=total, wall_recall=hits / total if total else None)
    raw_regions = truth.get("subregions") or {}
    regions = raw_regions.values() if isinstance(raw_regions, dict) else raw_regions
    coverage = []
    for region in regions:
        if region is None:
            continue
        p = _polygon(region)
        if p.area > 0:
            coverage.append(predicted.intersection(p).area / p.area)
    # Minimum is undefined when any reference region is unavailable.
    out["regions_scored"] = len(coverage)
    if coverage and len(coverage) == len(raw_regions):
        out["worst_region_coverage"] = min(coverage)
    out.update(score_status="empty_prediction" if predicted.is_empty else "ok",
               missed_area_m2=gt.area - intersection, extra_area_m2=predicted.area - intersection)
    return out


def evaluate_opening(proposal, truth, threshold_m=.25):
    """Fixed paired-endpoint tolerance on verified cut geometry and all four memberships."""
    cuts = [c for c in truth["cut_candidates"] if c["two_per_side"]]
    groups = (proposal or {}).get("groups")
    proposed = bool(groups)
    status = truth["cut_status"]
    result = dict(cut_truth=status, proposed=proposed, cut_endpoint_error_m=None,
                  grouping_correct=None, opening_hit=None, cut_and_group_hit=None)
    if status == "proxy_positive":
        result.update(opening_hit=False, cut_and_group_hit=False)
    if not proposed:
        return result
    if not cuts:
        return result
    sorted_groups = sorted(sorted(g) for g in groups)
    observed = (proposal or {}).get("segment")
    correct = [sorted(sorted(g) for g in cut["groups"]) == sorted_groups for cut in cuts]
    result["grouping_correct"] = any(correct)
    if observed is None:
        return result
    segment = np.asarray(observed, dtype=float)
    if segment.shape != (2, 2) or not np.isfinite(segment).all():
        return result
    distances = []
    for cut in cuts:
        target = np.asarray(cut["segment"])
        distances.append(float(min(np.linalg.norm(segment-o, axis=1).max() for o in [target, target[::-1]])))
    result.update(cut_endpoint_error_m=min(distances), opening_hit=min(distances) <= threshold_m,
                  cut_and_group_hit=any(g and d <= threshold_m for g, d in zip(correct, distances)))
    return result


def _number(x):
    return isinstance(x, (float, int, np.number)) and math.isfinite(x)


def _mean(rows, key):
    values = [r[key] for r in rows if _number(r.get(key))]
    return dict(n=len(values), mean=float(np.mean(values)) if values else None)


def _route_summary(rows):
    accepted = sum(bool(r.get("accepted", False)) for r in rows)
    requested = sum(bool(r.get("requested", r.get("proposed", False))) for r in rows)
    has_routes = any("accepted" in r for r in rows)
    positives = [r for r in rows if (r.get("cut_truth") or "") == "proxy_positive"]
    eligible = [r for r in rows if r.get("subgroup", {}).get("eligible_opening")]
    neg = [r for r in rows if r.get("cut_truth") == "known_no_2plus2"]
    return dict(rooms=len(rows), houses=len({r["house"] for r in rows}), accepted=accepted if has_routes else None,
                requested=requested, fallback=(len(rows)-accepted if has_routes else None),
                reasons=dict(Counter(str(r.get("reason", "unspecified")) for r in rows)),
                score_states=dict(Counter(r.get("score_status", "unspecified") for r in rows)),
                runtime_s=_mean(rows,"runtime_s"),
                annotations=dict(known_eligible=len(eligible), positives=len(positives), known_negative=len(neg),
                                 unknown=sum(r.get("cut_truth") == "unknown" for r in rows),
                                 proposed_on_positive=sum(bool(r.get("proposed")) for r in positives),
                                 opened_and_grouped=sum(bool(r.get("cut_and_group_hit")) for r in positives),
                                 proposed_on_negative=sum(bool(r.get("proposed")) for r in neg)),
                metrics={k: _mean(rows, k) for k in METRICS})


def _paired(pairs, seed, repeats):
    grouped = defaultdict(list)
    for house, d in pairs:
        grouped[house].append(d)
    if not pairs:
        return dict(n=0, houses=0, delta=None, ci95=None)
    house_keys = sorted(grouped)
    sums = np.asarray([sum(grouped[h]) for h in house_keys], dtype=float)
    sizes = np.asarray([len(grouped[h]) for h in house_keys], dtype=float)
    delta = float(sums.sum()/sizes.sum())
    ci = None
    if len(sums) > 1 and repeats > 0:
        rng = np.random.default_rng(seed)
        estimates = []
        for start in range(0, repeats, 80):
            picks = rng.integers(len(sums), size=(min(80, repeats-start), len(sums)))
            estimates.extend(sums[picks].sum(1)/sizes[picks].sum(1))
        ci = np.percentile(estimates, [2.5, 97.5]).tolist()
    return dict(n=len(pairs), houses=len(sums), delta=delta, ci95=ci,
                improved=sum(d>1e-8 for _,d in pairs), worsened=sum(d< -1e-8 for _,d in pairs),
                tied=sum(abs(d)<=1e-8 for _,d in pairs))


def aggregate(rows, baseline="A", candidate="C", seed=1, bootstrap=2000):
    """Room-equal point estimates, residential-cluster paired 95% intervals.

    Consume flat arm rows. The candidate-specific jointly scorable denominator
    accompanies every delta. Requested split, deployed split, and failed fits
    are preserved separately in the per-arm route and coverage summaries.
    """
    rows = list(rows)
    indexed = {}
    for r in rows:
        key = (r["uid"], r["arm"])
        if key in indexed:
            raise ValueError("Duplicate room and arm: " + str(key))
        indexed[key] = r
    flags = {k for r in rows for k, v in r.get("subgroup", {}).items() if isinstance(v, bool)}
    strata = {"all":rows}
    for flag in sorted(flags):
        strata[flag] = [r for r in rows if r.get("subgroup", {}).get(flag) is True]
    arms = sorted({r["arm"] for r in rows})
    output = {}
    for group, subset in strata.items():
        by_arm = {a: [r for r in subset if r["arm"] == a] for a in arms}
        left = {r["uid"]:r for r in by_arm.get(baseline, [])}
        paired = {}
        for arm in arms:
            if arm == baseline:
                continue
            metrics = {}
            for key in METRICS:
                values = []
                for b in by_arm[arm]:
                    a = left.get(b["uid"])
                    if a is not None and _number(a.get(key)) and _number(b.get(key)):
                        values.append((b["house"], b[key] - a[key]))
                metrics[key] = _paired(values, seed, bootstrap)
            paired[arm] = metrics
        output[group] = dict(arms={a: _route_summary(records) for a, records in by_arm.items()},
                             paired=paired)
    return dict(baseline=baseline, candidate=candidate, bootstrap=bootstrap, seed=seed, strata=output)


if __name__ == "__main__" and sys.argv[1:] == ["--mesh-worker"]:
    _serve_meshes()
