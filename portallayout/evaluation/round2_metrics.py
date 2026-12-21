"""Offline metric-plane diagnostics for a single paired room.

Only a scoring process should import this module. Inputs have already been
converted into the same physical coordinate frame as benchmark_geometry.
"""
import numpy as np

from portallayout.evaluation import benchmark_geometry


def _corners(xy):
    """Use the benchmark's duplicate and collinearity tolerances."""
    vertices = np.asarray(xy, dtype=float)
    edge = np.roll(vertices, -1, axis=0) - vertices
    length = np.linalg.norm(edge, axis=1)
    keep = length > 1e-9
    direction = edge[keep] / length[keep, None]
    dot = np.sum(direction * np.roll(direction, 1, axis=0), axis=1)
    vertices = vertices[keep][dot < 1.-1e-12]
    return vertices if len(vertices) >= 3 else None


def _boundary(xy):
    """One 128-point equal-arclength quadrature, including concave portions."""
    first = np.lexsort((xy[:, 1], xy[:, 0]))[0]
    xy = np.roll(xy, -first, axis=0)
    edge = np.roll(xy, -1, axis=0)-xy
    length = np.linalg.norm(edge, axis=1)
    unit = edge / length[:, None]
    perimeter = np.cumsum(length)
    position = (np.arange(128)+.5) * (perimeter[-1]/128)
    idx = np.searchsorted(perimeter, position)
    samples = xy[idx] + unit[idx]*(position-perimeter[idx]+length[idx])[:, None]
    # Dominant Manhattan direction modulo 90 degrees, weighted by wall length.
    resultant = length @ (unit[:, 0] + 1j*unit[:, 1])**4
    axis = resultant/perimeter[-1]
    return xy, unit, length, samples, axis


def _distance(points, target):
    """Mean distance to the other boundary, with endpoints limiting each projection."""
    xy, unit, length = target[:3]
    delta = points[:, None, :] - xy
    along = np.einsum("ijk,jk->ij", delta, unit)
    delta -= np.clip(along, 0., length)[..., None] * unit
    return np.sqrt(np.einsum("ijk,ijk->ij", delta, delta).min(axis=1)).mean()


def room_stats(pred, gt):
    """Retain original 2D/3D scores, in metres and fractions, with N/A as None.

    Distance and corner errors give equal weight to each direction. The corner
    diagnostic uses nearest neighbours rather than a one-to-one assignment.
    Missing and excess fractions use the same denominator as IoU.
    """
    try:
        row = benchmark_geometry.room_metrics(pred, gt)
    except ModuleNotFoundError as exc:
        if exc.name != "manifold3d":
            raise
        row = benchmark_geometry.room_metrics(dict(pred, floor_m=None), gt)
    row.update(wall_offset_m=None, corner_error_m=None, pred_walls=None,
               wall_count_error=None, axis_error_deg=None, missing_ratio=None, excess_ratio=None)
    if row["iou2d"] is None:
        return row

    union_m2 = row["area_m2"] + row["excess_m2"]
    row["missing_ratio"] = row["missing_m2"]/union_m2
    row["excess_ratio"] = row["excess_m2"]/union_m2
    p, g = _corners(pred["xy"]), _corners(gt["xy"])
    if p is None or g is None:
        return row
    row["pred_walls"] = len(p)
    row["wall_count_error"] = abs(len(p)-len(g))
    distance = np.linalg.norm(p[:, None, :]-g, axis=-1)
    row["corner_error_m"] = float(.5*(distance.min(0).mean()+distance.min(1).mean()))
    a, b = _boundary(p), _boundary(g)
    row["wall_offset_m"] = float(.5*(_distance(a[3], b)+_distance(b[3], a)))
    if min(abs(a[4]), abs(b[4])) > 1e-12:
        row["axis_error_deg"] = float(abs(np.angle(a[4]*b[4].conjugate(), deg=True))/4.)
    return row
