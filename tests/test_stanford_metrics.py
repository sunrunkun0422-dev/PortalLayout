import csv
import json
import unittest
from pathlib import Path

from portallayout.evaluation.stanford_metrics import _manifold, score_room


BOX = dict(s=[2, 2, 2], t=[0, 0, 0], R=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
SQUARE = [[-1, -1], [1, -1], [1, 1], [-1, 1]]


def tilted_mesh():
    # The ceiling slopes from z=0 to z=2, with its mean at z=1.
    vertices = [[x, y, z] for x, y in SQUARE for z in (-1, 1 + x)]
    faces = [[0, 4, 2], [0, 6, 4], [1, 3, 5], [1, 5, 7]]
    for u in range(0, 8, 2):
        v = (u + 2) % 8
        faces.extend([[u, v, v + 1], [u, v + 1, u + 1]])
    return dict(verts=vertices, faces=faces)


class TestFootprints(unittest.TestCase):
    def test_missing_and_failed_distinguished(self):
        self.assertEqual(score_room(None, None)["status"], "missing_gt")
        missing = score_room(BOX, None)
        self.assertEqual(missing["status"], "missing_prediction")
        self.assertEqual(missing["gt_area_m2"], 4)
        self.assertIsNone(missing["miss_m2"])
        failed = score_room(BOX, dict(status="inference_failed"))
        self.assertEqual(failed["status"], "inference_failed")
        self.assertIsNone(failed["iou2d"])
        invalid = score_room(BOX, dict(xy=[SQUARE[i] for i in [0, 2, 1, 3]]))
        self.assertEqual(invalid["status"], "invalid_prediction")
        self.assertIsNone(invalid["iou2d"])

    def test_unknown_or_invalid_scale_preserves_planar_iou(self):
        for extra, status in [({}, "missing_3d"), (dict(height_m=2.), "missing_3d"),
                              (dict(height_m=float("nan"), floor_m=0.), "invalid_3d")]:
            result = score_room(BOX, dict(xy=SQUARE, **extra))
            self.assertEqual(result["status"], status)
            self.assertEqual(result["iou2d"], 1.)
            self.assertIsNone(result["iou3d"])
            json.dumps(result, allow_nan=False)

    def test_world_coordinates(self):
        box = dict(BOX, s=[4, 2, 2], t=[-10, 5, 0], R=[[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        xy = [[-6, -8], [-6, -12], [-4, -12], [-4, -8]]
        result = score_room(box, dict(xy=xy))
        self.assertEqual(result["gt_xy"], xy)
        self.assertEqual(result["iou2d"], 1)


class TestSolids(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _manifold()
        except ModuleNotFoundError:
            raise unittest.SkipTest("Run via the PolyLayout Python with Manifold3D")

    def test_prism_translation_and_missed_area(self):
        for shift, expected in [(0, 1.), (1, 1 / 3), (3, 0.)]:
            xy = [[x + shift, y] for x, y in reversed(SQUARE)]
            result = score_room(BOX, dict(xy=xy, floor_m=-1, height_m=2))
            self.assertEqual(result["status"], "ok")
            self.assertAlmostEqual(result["iou2d"], expected)
            self.assertAlmostEqual(result["iou3d"], expected)
            self.assertEqual(result["miss_m2"], result["extra_m2"])
            self.assertEqual(result["miss_m2"], min(4, 2 * shift))
        shifted_z = score_room(BOX, dict(xy=SQUARE, floor_m=0, height_m=2))
        self.assertEqual(shifted_z["iou2d"], 1)
        self.assertAlmostEqual(shifted_z["iou3d"], 1 / 3)

    def test_tilted_mesh_preserves_ceiling_plane(self):
        result = score_room(BOX, tilted_mesh())
        self.assertEqual(result["iou2d"], 1)
        self.assertEqual(result["pred_height_m"], 2)
        self.assertAlmostEqual(result["iou3d"], 7 / 9)
        invalid = score_room(BOX, dict(tilted_mesh(), faces=[[0, 1, 999]]))
        self.assertEqual(invalid["status"], "invalid_3d")
        self.assertEqual(invalid["iou2d"], 1)
        self.assertIsNone(invalid["iou3d"])

    def test_local_stanford_area5b_crosscheck(self):
        project = Path(__file__).resolve().parents[1]
        run = project / "experiments/polylayout_stanford_area5b/run"
        labels = project.parent / "PolyLayout/pixloc/pixlib/datasets/2d3ds/layouts_test.json"
        if not all(p.is_file() for p in [labels, run / "per_room.csv", run / "predictions.json"]):
            self.skipTest("Local Stanford Area 5b reference results unavailable")
        gt = json.loads(labels.read_text())
        preds = json.loads((run / "predictions.json").read_text())
        with (run / "per_room.csv").open() as stream:
            reference = {row["scene"]: row for row in csv.DictReader(stream)}
        self.assertEqual(len(reference), 26)
        self.assertEqual({p["scene"] for p in preds}, set(reference))
        for pred in preds:
            name = pred["scene"]
            result = score_room(gt[name], pred)
            self.assertEqual(result["status"], "ok", name)
            self.assertAlmostEqual(result["iou2d"], float(reference[name]["footprint_iou"]), delta=1e-12)
            self.assertAlmostEqual(result["iou3d"], float(reference[name]["iou3d"]), delta=1e-5)
            json.dumps(result, allow_nan=False)
