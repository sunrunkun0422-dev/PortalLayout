"""Paired statistics and fixed pose conversion, independent of benchmark files."""
import unittest

import numpy as np

from portallayout.evaluation.stanford_compare import aggregate, METRICS, _mean


def row(portal, poly, base):
    result = {model+"_"+k:value for k in METRICS for model,value in
              [("portal",portal),("poly",poly),("base",base)]}
    for key in ("iou2d", "iou3d"):
        result["delta_"+key] = portal-poly if None not in (portal,poly) else None
    return result


class TestCommonSet(unittest.TestCase):
    def test_missing_is_neither_a_loss_nor_a_zero(self):
        summary = aggregate("test", [row(.8,.5,.7), row(.2,.2,.1), row(None,.5,None), row(.2,None,.1)])
        self.assertEqual(summary["rooms"], 4)
        self.assertEqual(summary["common_iou2d"], 2)
        self.assertEqual(summary["portal_valid_iou2d"], 3)
        self.assertEqual(summary["poly_valid_iou2d"], 3)
        self.assertAlmostEqual(summary["delta_iou2d"], .15)
        self.assertEqual([summary[k+"_iou2d"] for k in ("wins","losses","ties")], [1,0,1])
        self.assertIsNone(_mean([.9, None, .6]))

    def test_zero_support(self):
        result = aggregate("test", [row(None, .8, None)])
        self.assertIsNone(result["delta_iou3d"])
        self.assertIsNone(result["poly_iou3d"])
        self.assertEqual(result["common_iou3d"],0)


class TestCamera(unittest.TestCase):
    def test_reflected_frame_and_yaw(self):
        from portallayout.evaluation.stanford_portal import posed, ray_error
        from experiments.polylayout_four_view.frontend import world_rays

        for yaw in [0., 90., -135.]:
            c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            R = np.array([[c,-s,0], [0,0,-1], [s,c,0]])
            center = [1., 2., 6.4]
            record = dict(uid="x", camera_rt_matrix=np.c_[R,-R@center], center_xyz_m=center)
            result = posed(record, 1.43)
            np.testing.assert_allclose(result["center"], [-1,2])
            self.assertAlmostEqual(result["rotation"], yaw)
            self.assertEqual(result["camera_height_m"], 1.43)
            self.assertLess(ray_error(record, world_rays(256,yaw)), 1e-4)
