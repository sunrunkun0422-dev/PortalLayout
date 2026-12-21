"""Stanford 2D-3D-S room scores in the original metric world frame.

The MultiViewRoomLayout cuboid maps world points to local coordinates by
R @ x + t. PolyLayout exports alternating floor and ceiling vertices. Retain
the full 3D orientation of both for the solid intersection.
"""
from importlib import machinery, util
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon


def _manifold():
    try:
        import manifold3d
        return manifold3d
    except ModuleNotFoundError:
        # The local PolyLayout Python 3.10 installation uses a vendored wheel.
        site = Path(__file__).resolve().parents[2] / "experiments/polylayout_gap_diagnosis/vendor/site"
        spec = machinery.PathFinder.find_spec("manifold3d", [str(site)])
        if spec is None:
            raise
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[spec.name] = module
        return module


def _polygon(points):
    xy = np.asarray(points, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
        raise ValueError("Expected finite XY coordinates")
    poly = Polygon(xy)
    if not poly.is_valid or poly.area <= 0:
        raise ValueError("Invalid footprint")
    return poly


def _solid(m, vertices, triangles):
    faces = np.asarray(triangles)
    if (faces.ndim != 2 or faces.shape[1] != 3 or not faces.size
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Invalid triangle indices")
    return m.Manifold(m.Mesh(np.ascontiguousarray(vertices, np.float32),
                             np.ascontiguousarray(faces, np.uint32)))


def _volume_iou(s, t, rotation, xy, vertices, pred, height):
    m = _manifold()
    cube = m.Manifold.cube(tuple(s), center=True).to_mesh()
    world = (np.asarray(cube.vert_properties[:, :3], dtype=float) - t) @ rotation
    gt = _solid(m, world, cube.tri_verts)
    if vertices is not None:
        other = _solid(m, vertices, pred["faces"])
    else:
        floor = float(pred["floor_m"])
        if not np.isfinite(floor):
            raise ValueError("Invalid floor elevation")
        section = m.CrossSection([xy], m.FillRule.EvenOdd)
        other = section.extrude(height).translate((0., 0., floor))
    for body in (gt, other):
        if body.status() != m.Error.NoError or body.volume() <= 0:
            raise ValueError("Invalid room solid")
    intersection = gt ^ other
    if intersection.status() != m.Error.NoError:
        raise ValueError("Boolean intersection failed")
    overlap = intersection.volume()
    score = overlap / (gt.volume() + other.volume() - overlap)
    if not -1e-6 <= score <= 1 + 1e-6:
        raise ValueError("Invalid intersection volume")
    return float(np.clip(score, 0., 1.))


def score_room(cuboid, pred):
    """Compare a PolyLayout mesh or an XY prism to a Stanford cuboid.

    XY outlines are returned as open rings. A missing height or invalid mesh
    leaves the planar scores intact. Undefined metrics are represented by None.
    """
    out = dict(iou2d=None, iou3d=None, gt_xy=None, pred_xy=None,
               gt_area_m2=None, pred_area_m2=None, miss_m2=None, extra_m2=None,
               gt_height_m=None, pred_height_m=None, status="missing_gt")
    if not cuboid:
        return out
    try:
        s, t, rotation = (np.asarray(cuboid[k], dtype=float) for k in ("s", "t", "R"))
        if (s.shape != (3,) or t.shape != (3,) or rotation.shape != (3, 3)
                or not all(np.isfinite(v).all() for v in (s, t, rotation)) or min(s) <= 0
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                or np.linalg.det(rotation) <= 0):
            raise ValueError("Invalid cuboid transform")
        corners = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]]) / 2
        bottom = ((corners * s - t) @ rotation)[:, :2]
        gt = _polygon(bottom)
    except (KeyError, ValueError, TypeError):
        out["status"] = "invalid_gt"
        return out
    out.update(gt_xy=bottom.tolist(), gt_area_m2=float(gt.area),
               gt_height_m=float(s[2] * rotation[2, 2]), status="missing_prediction")
    if not pred:
        return out
    if pred.get("status", "ok") != "ok":
        out["status"] = str(pred["status"])
        return out
    vertices = None
    try:
        if "verts" in pred:
            vertices = np.asarray(pred["verts"], dtype=float)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) % 2:
                raise ValueError("Expected paired floor and ceiling vertices")
            footprint = _polygon(vertices[::2, :2])
        else:
            footprint = _polygon(pred["xy"])
    except (KeyError, ValueError, TypeError):
        out["status"] = "invalid_prediction"
        return out
    overlap = gt.intersection(footprint).area
    xy = np.array(footprint.exterior.coords)[:-1]
    out.update(pred_xy=xy.tolist(), pred_area_m2=float(footprint.area),
               miss_m2=float(max(0., gt.area - overlap)),
               extra_m2=float(max(0., footprint.area - overlap)),
               iou2d=float(min(1., overlap / (gt.area + footprint.area - overlap))),
               status="missing_3d")
    try:
        if vertices is not None:
            dz = vertices[1::2, 2] - vertices[::2, 2]
            if not np.isfinite(vertices).all() or not np.all(dz > 0):
                raise ValueError("Invalid mesh elevations")
            height = float(dz.mean())
        elif pred.get("height_m") is not None:
            height = float(pred["height_m"])
            if not np.isfinite(height) or height <= 0:
                raise ValueError("Invalid prism height")
        else:
            return out
        out["pred_height_m"] = height
        if pred.get("faces" if vertices is not None else "floor_m") is None:
            return out
        out["iou3d"] = _volume_iou(s, t, rotation, xy, vertices, pred, height)
        out["status"] = "ok"
    except (ValueError, RuntimeError, TypeError, ArithmeticError):
        out["status"] = "invalid_3d"
    return out
