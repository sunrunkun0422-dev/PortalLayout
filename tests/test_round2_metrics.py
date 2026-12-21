"""Numerical and missing-data contracts for round-two room comparisons."""
import json
import unittest

import numpy as np

from portallayout.evaluation import benchmark_geometry, round2_metrics as metrics


def square(shift=0., theta=0.):
    angle = np.deg2rad(theta)
    c, s = np.cos(angle), np.sin(angle)
    xy = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]) @ [[c,s],[-s,c]] + [shift,0.]
    return dict(status="ok", xy=xy.tolist())


class RoomStats(unittest.TestCase):
    def test_identity_with_repetition_and_collinear_subdivision(self):
        pred = dict(xy=[[0,.5],[0,1],[1,1],[1,0],[1,0],[0,0],[0,.5]])
        score = metrics.room_stats(pred, square())
        self.assertEqual(score["iou2d"],1.)
        self.assertIsNone(score["iou3d"])
        self.assertEqual(score["pred_walls"],4)
        for key in ("wall_offset_m","corner_error_m","wall_count_error",
                    "axis_error_deg","missing_ratio","excess_ratio"):
            self.assertAlmostEqual(score[key],0.)
        json.dumps(score,allow_nan=False)

    def test_shared_iou_denominator_and_corner_distance(self):
        x = metrics.room_stats(square(.25),square())
        self.assertAlmostEqual(x["iou2d"],.60)
        self.assertAlmostEqual(x["corner_error_m"],.25)
        self.assertAlmostEqual(x["missing_ratio"],.20)
        self.assertAlmostEqual(x["excess_ratio"],.20)
        self.assertAlmostEqual(x["wall_offset_m"],.125)
        self.assertAlmostEqual(sum(x[k] for k in ("iou2d","missing_ratio","excess_ratio")),1.)

    def test_extra_walls_and_direction_symmetry(self):
        lshape = dict(xy=[[0,0],[1,0],[1,.5],[.5,.5],[.5,1],[0,1]])
        a,b = metrics.room_stats(lshape,square()),metrics.room_stats(square(),lshape)
        self.assertEqual(a["pred_walls"],6)
        self.assertEqual(a["wall_count_error"],2)
        self.assertEqual(a["vertices_count"],4)
        self.assertAlmostEqual(a["missing_ratio"],.25)
        self.assertAlmostEqual(b["excess_ratio"],.25)
        for key in ("wall_offset_m","corner_error_m","wall_count_error","axis_error_deg"):
            self.assertAlmostEqual(a[key],b[key])

    def test_orientation_and_undefined_axis(self):
        self.assertAlmostEqual(metrics.room_stats(square(theta=83),square())["axis_error_deg"],7.)
        theta = np.arange(8)*np.pi/4.
        octagon = dict(xy=np.stack((np.cos(theta),np.sin(theta)),axis=1))
        score = metrics.room_stats(octagon,square())
        self.assertIsNone(score["axis_error_deg"])
        self.assertIsNotNone(score["wall_offset_m"])

    def test_absent_geometry_and_height(self):
        for missing in (None,dict(status="no_view"),dict(xy=[[0,0],[1,1],[0,1],[1,0]])):
            for pred,gt in ((missing,square()),(square(),missing)):
                score = metrics.room_stats(pred,gt)
                for k in ("iou2d","iou3d","missing_ratio","wall_offset_m","pred_walls"):
                    self.assertIsNone(score[k])
        a,b = square(),square()
        a.update(height_m=3.,floor_m=0.)
        b.update(height_m=2.75)
        x = metrics.room_stats(a,b)
        self.assertAlmostEqual(x["height_error_m"],.25)
        self.assertIsNone(x["iou3d"])

    def test_3d_agrees_with_benchmark(self):
        a,b = square(),square()
        a.update(height_m=3.,floor_m=0.)
        b = benchmark_geometry._cuboid(dict(R=np.eye(3),t=[-.5,-.5,-1.],s=[1.,1.,2.]))
        x = metrics.room_stats(a,b)
        try:
            benchmark_geometry._manifold()
        except ModuleNotFoundError:
            self.assertIsNone(x["iou3d"])
            return
        for key,value in benchmark_geometry.room_metrics(a,b).items():
            self.assertEqual(x[key],value)
        self.assertAlmostEqual(x["iou3d"],2./3.,places=6)


if __name__=="__main__":
    unittest.main()
