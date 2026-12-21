import json
import unittest
from unittest.mock import patch

import numpy as np

from portallayout.evaluation import wall_transfer_score as scoring


class WallTransferScoreTests(unittest.TestCase):
    def test_validity_and_quarter_meter_ties(self):
        obs = dict(near=np.array([1.5, 1., 2.25, 1., 0., 0.]),
                   far=np.array([2.5, 2.25, 4., 5., 0., 0.]))
        depth = np.array([1.75, 1., 3., 3., 2., 2.])
        gt = np.array([2., 2., 2., 2., 2., np.nan])
        valid = np.array([True, True, True, True, False, True])
        self.assertEqual(scoring._ray_metrics(obs, depth, gt, valid),
                         dict(n_valid=4, n_hard=2, rescued=1, damaged=2, mae_m=.8125))

    def test_one_pool_no_labels_in_fits_and_native_stanford_axes(self):
        uid = "office"
        depth = np.ones((2, 256))
        obs = dict(centers=np.array([[-3., 0.], [-3., .5]]),
                   rays=np.tile([1., 0.], (2, 256, 1)), near=2*depth, far=2*depth)
        cuboid = dict(R=np.eye(3), t=[-3., 0., -1.5], s=[2., 2., 3.])
        half = dict(status="ok", polygon=[[-3, -1], [-3, 1], [-2, 1], [-2, -1]], height_m=3.)
        full = dict(status="ok", polygon=[[-4, -1], [-4, 1], [-2, 1], [-2, -1]], height_m=2.8)
        pool = [half, full] + [dict(status="radial_failed")] * 3
        with patch.object(scoring, "_stanford_index", return_value={uid: None}), \
                patch.object(scoring, "_stanford_room", return_value=(obs, .2)), \
                patch.object(scoring.geometry, "_read", return_value={uid: cuboid}), \
                patch.object(scoring.module_study, "five_fits", return_value=pool) as fits, \
                patch.object(scoring.module_study, "select", return_value=(1, full)) as select:
            row = scoring.score_depths("stanford", 2, {uid: depth})[uid]
        fits.assert_called_once_with(obs, depth)
        self.assertIs(select.call_args.args[0], pool)
        self.assertIs(select.call_args.args[1], obs)
        self.assertFalse(select.call_args.args[3].any())
        self.assertEqual((row["one"], row["five"]), (.5, 1.))
        self.assertEqual((row["missing_m2"], row["excess_m2"]), (0., 0.))
        self.assertEqual((row["height_m"], row["floor_m"]), (2.8, .2))
        self.assertEqual((row["n_hard"], row["rescued"], row["damaged"]), (512, 512, 0))
        self.assertEqual(row["xy"][0], [4., -1.])
        self.assertEqual(row["failed_candidates"], 3)
        json.dumps(row, allow_nan=False)

    def test_failed_fit_retains_ray_denominator_and_no_fake_iou(self):
        uid = "room"
        room = {k: np.ones((4, 256)) for k in scoring.inputs.old.OBSERVATIONS}
        room.update(gt=np.ones((4, 256)), valid=np.ones((4, 256), dtype=bool),
                    polygon=np.array([[0, 0], [0, 1], [1, 1], [1, 0]]))
        room["valid"][0, 0] = False
        with patch.object(scoring.inputs, "groups", return_value={"selection": [uid]}), \
                patch.object(scoring, "_zind_room", return_value=room), \
                patch.object(scoring.module_study, "five_fits",
                             return_value=[dict(status="radial_failed")] * 5) as fits:
            row = scoring.score_depths("selection", 2, {uid: room["near"][:2]})[uid]
        self.assertEqual(set(fits.call_args.args[0]), set(scoring.inputs.old.OBSERVATIONS))
        self.assertTrue(row["failed"])
        self.assertEqual((row["one"], row["five"], row["xy"]), (None, None, None))
        self.assertEqual(row["n_valid"], 511)
        self.assertEqual(row["mae_m"], 0.)
        json.dumps(row, allow_nan=False)

    def test_out_of_split_room_and_illegal_stanford_view_count(self):
        with patch.object(scoring.inputs, "groups", return_value={"calibration": ["other"]}):
            with self.assertRaises(ValueError):
                scoring.score_depths("calibration", 4, {"room": np.ones((4, 256))})
        with self.assertRaises(ValueError):
            scoring.score_depths("stanford", 4, {})


if __name__ == "__main__":
    unittest.main()
