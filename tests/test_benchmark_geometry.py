"""Independent scoring tests and optional frozen-data regressions."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from portallayout.evaluation.benchmark_geometry import (
    STANFORD, ZIND, _cuboid, _height, floor_metrics, room_metrics, truth,
)
from portallayout.evaluation.stanford_metrics import _manifold

ROOT = Path(__file__).resolve().parents[1]
SQUARE = [[0., 0.], [2., 0.], [2., 2.], [0., 2.]]
ROOM = dict(status="ok", xy=SQUARE, floor_m=0., height_m=2.)


def read(path):
    return json.loads(path.read_bytes())


def archived_mesh(row, mirror=False):
    vertices = np.asarray(row["verts"], dtype=float)
    if mirror:
        vertices[:, 0] *= -1.
    bottom, top = sorted((vertices[::2], vertices[1::2]), key=lambda x: x[:, 2].mean())
    return dict(status="ok", xy=bottom[:, :2].tolist(), height_m=float((top - bottom)[:, 2].mean()),
                floor_m=float(bottom[:, 2].mean()), vertices=vertices.tolist(), faces=row["faces"])


class GeometryTests(unittest.TestCase):
    def test_unavailable_prediction_preserves_gt_attributes(self):
        for bad in (None, {"status": "failed", "xy": SQUARE},
                    {"xy": [SQUARE[i] for i in [0, 1, 3, 2]]}, {"xy": [[np.nan, 1]] * 4}):
            result = room_metrics(bad, ROOM)
            for name in ("iou2d", "missing_m2", "excess_m2", "iou3d", "height_error_m"):
                self.assertIsNone(result[name])
            self.assertEqual(result["area_m2"], 4.)
            self.assertEqual(result["shape"], "rectangle")
            self.assertEqual(result["vertices_count"], 4)
            json.dumps(result, allow_nan=False)

    def test_straight_vertices_and_irregular_quadrilateral(self):
        # The ring starts and ends in the middle of a wall.
        gt = dict(ROOM, xy=[[1., 0.], *SQUARE[1:], SQUARE[0], SQUARE[0], [1., 0.]])
        metrics = room_metrics(ROOM, gt)
        self.assertEqual(metrics["vertices_count"], 4)
        self.assertEqual(metrics["shape"], "rectangle")
        self.assertEqual(metrics["iou2d"], 1.)
        trapezoid = dict(ROOM, xy=[*SQUARE[:2], [1., 2.], [0., 2.]])
        self.assertEqual(room_metrics(ROOM, trapezoid)["shape"], "complex")

    def test_partial_and_empty_floor(self):
        next_room = dict(ROOM, xy=[[x + 2, y] for x, y in SQUARE])
        labels = {"a": ROOM, "b": next_room}
        scores = floor_metrics({"a": ROOM, "b": {"status": "missing"}}, labels)
        self.assertEqual(scores, dict(iou2d=.5, area_m2=8., missing_m2=4., excess_m2=0., overlap_m2=0.))
        self.assertEqual(floor_metrics({"a": ROOM, "b": ROOM}, labels)["overlap_m2"], 4.)
        self.assertIsNone(floor_metrics({}, labels)["iou2d"])
        self.assertIsNone(floor_metrics({"a": ROOM}, dict(labels, b=None))["iou2d"])

    def test_zind_height_eligibility_and_priority(self):
        def view(height, primary=False):
            return dict(layout_complete=dict(vertices=SQUARE), ceiling_height=height, is_primary=primary,
                        floor_plan_transformation=dict(scale=.5), is_ceiling_flat=True)
        parts = {"p": {"a": view(2.04), "b": view(2., True)}}
        self.assertEqual(_height(parts, 3.), 3.)
        parts["p"]["a"]["is_ceiling_flat"] = False
        self.assertIsNone(_height(parts, 3.))
        parts["p"]["a"] = view(2.14)
        self.assertIsNone(_height(parts, 3.))

    def test_prism_vertical_offset_and_no_height(self):
        shifted = room_metrics(dict(ROOM, floor_m=1.), ROOM)
        self.assertAlmostEqual(shifted["iou3d"], 1. / 3.)
        self.assertEqual(shifted["iou2d"], 1.)
        self.assertEqual(shifted["height_error_m"], 0.)
        missing = room_metrics(ROOM, dict(ROOM, height_m=None))
        self.assertIsNone(missing["height_error_m"])
        self.assertIsNone(missing["iou3d"])
        self.assertEqual(missing["iou2d"], 1.)


class SolidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _manifold()
        except ModuleNotFoundError:
            raise unittest.SkipTest("Requires the PolyLayout environment with Manifold3D")

    def test_tilted_ground_truth_retains_full_mesh(self):
        c, s = np.cos(.2), np.sin(.2)
        gt = _cuboid(dict(R=[[1, 0, 0], [0, c, -s], [0, s, c]], t=[0, 0, 0], s=[2, 2, 2]))
        approx = {k: gt[k] for k in ROOM}
        self.assertAlmostEqual(room_metrics(gt, gt)["iou3d"], 1.)
        self.assertAlmostEqual(room_metrics(approx, gt)["iou2d"], 1.)
        self.assertLess(room_metrics(approx, gt)["iou3d"], .95)
        invalid = room_metrics(dict(gt, faces=[[0, 1, 123]]), gt)
        self.assertIsNone(invalid["iou3d"])
        self.assertAlmostEqual(invalid["iou2d"], 1.)

    def test_0528_archived_draw_and_all(self):
        archive = ROOT / "deliverables/polylayout_0528_all55/results.json"
        path = ROOT / "experiments/polylayout_0528_all55/predictions"
        if not (ZIND.exists() and archive.is_file() and path.is_dir()):
            self.skipTest("Local ZInD archive not available")
        for mode in ("draw_joint", "ragged_all"):
            expected = read(archive)["cases"][mode]
            pred = {k: archived_mesh(v["mesh"], True)
                    for k, v in read(path / (mode + ".json"))["predictions"].items()}
            # Intentionally leave all observation lists empty.
            labels = truth(dict(dataset="zind", group="0528/floor_01", rooms={k: [] for k in pred}))
            self.assertEqual(len(labels), 9)
            self.assertEqual(sum(v["height_m"] is not None for v in labels.values()), 7)
            self.assertAlmostEqual(floor_metrics(pred, labels)["iou2d"], expected["floor_iou"], delta=1e-12)
            for room, gt in labels.items():
                result = room_metrics(pred[room], gt)
                row = expected["rooms"][room]
                self.assertAlmostEqual(result["iou2d"], row["iou"], delta=1e-12)
                if row["iou3d"] is None:
                    self.assertIsNone(result["iou3d"])
                else:
                    self.assertAlmostEqual(result["iou3d"], row["iou3d"], delta=1e-6)

    def test_stanford_released_pairs(self):
        path = ROOT / "experiments/stanford_comparison"
        source = path / "run/portal/predictions_123.json"
        if not (STANFORD.is_file() and (path / "rooms.csv").is_file() and source.exists()):
            self.skipTest("Local Stanford archive not available")
        with (path / "rooms.csv").open(encoding="utf-8-sig") as f:
            expected = {r["scene"]: r for r in csv.DictReader(f)}
        portal = {r["scene"]: r["adaptive"] for r in read(source)}
        poly = {r["scene"]: archived_mesh(r)
                for p in (path / "run/poly_stream").glob("area_*/predictions.json") for r in read(p)}
        self.assertEqual(len(expected), 160)
        self.assertEqual(set(expected), set(poly))
        for area in sorted({k.split(":")[0] for k in expected}):
            group = {k: [] for k in expected if k.startswith(area + ":")}
            labels = truth(dict(dataset="stanford", group=area, rooms=group))
            for key, gt in labels.items():
                for predictions, prefix in ((poly, "poly_"), (portal, "portal_123_")):
                    scores = room_metrics(predictions[key], gt)
                    for metric, tolerance in (("iou2d", 1e-12), ("iou3d", 1e-6)):
                        self.assertAlmostEqual(scores[metric], float(expected[key][prefix + metric]),
                                               delta=tolerance, msg=(key, prefix, metric))


if __name__ == "__main__":
    unittest.main()
