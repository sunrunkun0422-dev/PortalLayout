"""Offline room and floor scoring in the dataset's native metric frame.

Only the scorer reads labels. A case's room keys define its denominator,
including empty observation lists. Mesh callers must already have converted
PolyLayout's reflected ZInD world X back to native X.
"""
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from shapely.errors import ShapelyError
from shapely.geometry import Polygon
from shapely.ops import unary_union

from portallayout.evaluation.stanford_metrics import _manifold, _solid

DATA = Path(__file__).resolve().parents[2] / "data"
ZIND = DATA / "PortalLayout-ZInD-v1"
STANFORD = DATA / "PortalLayout-2D3DS-v1/labels/cuboids.json"


@lru_cache(maxsize=12)
def _read(path):
    return json.loads(path.read_bytes())


def _finite(value):
    return isinstance(value, (int, float, np.number)) and math.isfinite(value)


def _height(parts, scale):
    """Frozen ZInD policy: prefer primary, flat ceiling and <=10 cm spread."""
    sources = sorted((not p.get("is_primary"), part, name, p)
                     for part, panoramas in parts.items() for name, p in panoramas.items())
    heights = []
    for _, _, _, p in sources:
        if not (p.get("layout_complete") or {}).get("vertices"):
            continue
        h = p.get("ceiling_height")
        s = (p.get("floor_plan_transformation") or {}).get("scale")
        if (p.get("is_ceiling_flat") is not True or not _finite(h) or h <= 0
                or not _finite(s) or s <= 0):
            return None
        heights.append(h * s * scale)
    if heights and max(heights) - min(heights) <= 0.10:
        return heights[0]
    return None


def _cuboid(ref):
    # Invert local = R @ world + t. Preserve the original tilted bottom and
    # ceiling in the solid, and measure height along the world's vertical.
    rotation, t, size = (np.asarray(ref[k], dtype=float) for k in ("R", "t", "s"))
    if (rotation.shape != (3, 3) or t.shape != (3,) or size.shape != (3,)
            or not np.isfinite([t, size]).all() or min(size) <= 0
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or np.linalg.det(rotation) <= 0):
        raise ValueError("Invalid Stanford cuboid")
    bottom = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]]) * size / 2
    world = (np.vstack([bottom, bottom + [0., 0., size[2]]]) - t) @ rotation
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, i + 4], [j, j + 4, i + 4]])
    return dict(status="ok", xy=world[:4, :2].tolist(), floor_m=float(world[:4, 2].mean()),
                height_m=float(size[2] * rotation[2, 2]), vertices=world.tolist(), faces=faces)


def truth(case):
    """Read the declared rooms without conditioning GT on the sampled views."""
    if case["dataset"] == "stanford":
        labels = _read(STANFORD)
        return {name: _cuboid(labels[name]) for name in case["rooms"]}
    if case["dataset"] != "zind":
        raise ValueError("Unknown benchmark dataset")
    house, floor = case["group"].split("/")
    split = next(s for s, houses in _read(ZIND / "splits/official.json").items() if house in houses)
    labels = _read(ZIND / "labels" / split / house / (floor + ".json"))
    raw = _read(DATA / "ZInD" / house / "zind_data.json")
    scale = labels["meters_per_unit"]
    if not _finite(scale) or scale <= 0:
        return {r: dict(status="missing_metric_scale", xy=None, floor_m=None, height_m=None)
                for r in case["rooms"]}
    groups = raw["merger"][floor]
    if raw["scale_meters_per_coordinate"][floor] != scale or set(groups) != set(labels["layout_complete"]):
        raise ValueError("ZInD raw and prepared annotations disagree: " + case["group"])
    return {r: dict(status="ok", xy=(np.asarray(labels["layout_complete"][r]) * scale).tolist(),
                    floor_m=0., height_m=_height(groups[r], scale)) for r in case["rooms"]}


def _footprint(record):
    if not record or record.get("status", "ok") != "ok":
        return None
    try:
        xy = np.asarray(record.get("xy"), dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
            return None
        poly = Polygon(xy)
        if poly.is_valid and poly.area > 0 and math.isfinite(poly.area):
            return poly
    except (ValueError, TypeError, ShapelyError):
        pass
    return None


def _shape(poly):
    """Skip repeated and straight vertices, even across the ring's start."""
    xy = np.asarray(poly.exterior.coords)
    edges = np.diff(xy, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    use = lengths > 1e-9
    directions = edges[use] / lengths[use, None]
    if len(directions) < 3:
        return 0, "unknown"
    dot = np.sum(directions * np.roll(directions, 1, axis=0), axis=1)
    dot = dot[dot < 1 - 1e-12]
    rectangular = len(dot) == 4 and np.all(abs(dot) <= math.sin(math.radians(10)))
    return len(dot), "rectangle" if rectangular else "complex"


def _planar(pred, gt):
    if gt is None or pred is None:
        return dict(iou2d=None, missing_m2=None, excess_m2=None)
    overlap = pred.intersection(gt).area
    return dict(iou2d=float(np.clip(overlap / (pred.area + gt.area - overlap), 0., 1.)),
                missing_m2=max(0., gt.area - overlap), excess_m2=max(0., pred.area - overlap))


def _body(m, record):
    if "vertices" in record or "faces" in record:
        vertices = np.asarray(record["vertices"], dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError("Invalid 3D vertices")
        body = _solid(m, vertices, record["faces"])
        # Reflecting world X reverses winding for an otherwise closed mesh.
        if body.status() == m.Error.NoError and body.volume() < 0:
            body = _solid(m, vertices, np.asarray(record["faces"])[:, ::-1])
    else:
        section = m.CrossSection([np.asarray(record["xy"], dtype=float)], m.FillRule.EvenOdd)
        body = section.extrude(record["height_m"]).translate((0., 0., record["floor_m"]))
    if body.status() != m.Error.NoError or not body.volume() > 0:
        raise ValueError("Invalid 3D solid")
    return body


def _volume_iou(a, b, pred, gt):
    if not any("vertices" in r or "faces" in r for r in (pred, gt)):
        low = max(r["floor_m"] for r in (pred, gt))
        high = min(r["floor_m"] + r["height_m"] for r in (pred, gt))
        overlap = a.intersection(b).area * max(0., high - low)
        total = a.area * pred["height_m"] + b.area * gt["height_m"]
    else:
        m = _manifold()
        p, g = _body(m, pred), _body(m, gt)
        intersection = p ^ g
        if intersection.status() != m.Error.NoError:
            return None
        overlap = intersection.volume()
        total = p.volume() + g.volume()
    ratio = overlap / (total - overlap)
    return float(np.clip(ratio, 0., 1.)) if -1e-6 <= ratio <= 1 + 1e-6 else None


def room_metrics(pred, gt):
    """Keep valid 2D scores when heights or meshes are unavailable."""
    p, g = _footprint(pred), _footprint(gt)
    count, shape = _shape(g) if g is not None else (None, "unknown")
    out = dict(**_planar(p, g), iou3d=None, height_error_m=None, area_m2=g.area if g is not None else None,
               vertices_count=count, shape=shape)
    if p is None or g is None:
        return out
    if not all(_finite(r.get("height_m")) and r["height_m"] > 0 for r in (pred, gt)):
        return out
    out["height_error_m"] = float(abs(pred["height_m"] - gt["height_m"]))
    if all(_finite(r.get("floor_m")) for r in (pred, gt)):
        try:
            out["iou3d"] = _volume_iou(p, g, pred, gt)
        except (KeyError, TypeError, ValueError, RuntimeError, ArithmeticError, ShapelyError):
            pass
    return out


def floor_metrics(preds, gts):
    """All reference rooms contribute, even if a room has zero observations."""
    gt = [_footprint(r) for r in gts.values()]
    pred = [p for p in map(_footprint, preds.values()) if p is not None]
    g = unary_union(gt) if gt and all(p is not None for p in gt) else None
    p = unary_union(pred) if pred else None
    return dict(**_planar(p, g), area_m2=g.area if g is not None else None,
                overlap_m2=max(0., sum(r.area for r in pred) - p.area) if p is not None else None)
