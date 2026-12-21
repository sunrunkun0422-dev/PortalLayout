import unittest

import numpy as np
import torch

from portallayout.datasets.layout_rays import _crossings, view_states


class CrossingTests(unittest.TestCase):
    def test_first_matching_segment_of_camera_region_only(self):
        def side(x, region="r", status="matched"):
            return dict(region=region, status=status, xy=[[x, -1], [x, 1]])
        annotation = dict(uid="case", panos={"v": {"region": "r"}},
                          graph={"side_openings": [side(2), side(.4, "other"),
                                                   side(4), side(-1), side(3, status="unknown")]})
        sample = dict(centers=np.zeros((1, 2)), rays=np.tile([1., 0.], (1, 4, 1)), view_ids=["v"],
                      gt=np.full((1, 4), 5.), valid=np.array([[True, True, True, False]]),
                      continuation=np.array([[1, 0, -1, 1]]))
        hits = _crossings(sample, annotation)
        self.assertEqual(hits[0, 0], 2.)
        self.assertTrue(np.isnan(hits[0, 1:]).all())
        sample["gt"][0, 0] = 2.25
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            _crossings(sample, annotation)


class ViewStateTests(unittest.TestCase):
    def setUp(self):
        rays = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        self.obs = dict(centers=torch.tensor([[[0., 0.], [-1., 0.], [-2., 0.]]]),
                        rays=rays.repeat(1, 3, 1, 1),
                        grid=torch.tensor([.5, 1., 1.25, 1.5, 1.75, 2., 2.5]))
        self.targets = dict(gt=torch.full((1, 3, 4), 1.), valid=torch.ones((1, 3, 4), dtype=torch.bool))
        self.targets["gt"][0, 1, 0] = 2.5
        self.targets["gt"][0, 2, 0] = 3.75

    def test_threshold_inclusive_and_neighbor_order(self):
        states = view_states(self.obs, self.targets)
        self.assertEqual(states.dtype, torch.long)
        self.assertEqual(states.shape, (1, 3, 4, 7, 2))
        self.assertEqual(states[0, 0, 0, :, 0].tolist(), [1, 1, 0, 0, 0, 2, 2])
        self.assertEqual(states[0, 0, 0, :, 1].tolist(), [1, 1, 1, 0, 0, 0, 2])
        # For anchor 1 the first neighbour is 0, the second is 2.
        self.assertEqual(states[0, 1, 0, 1].tolist(), [-1, 1])

    def test_rotated_mirrored_panorama_and_batch_isolation(self):
        # Avoid exactly half-column ties in this four-column synthetic ERP.
        self.obs["centers"][0, 1, 1] = .1
        reference = view_states(self.obs, self.targets)
        for mapping, names in ((self.obs, ("centers", "rays")), (self.targets, ("gt", "valid"))):
            for name in names:
                x = mapping[name]
                y = x.clone()
                if name != "centers":
                    y[:, 1] = x[:, 1].flip(1).roll(2, dims=1)
                mapping[name] = torch.cat((x, y))
        self.targets["valid"][0] = False
        states = view_states(self.obs, self.targets)
        self.assertTrue((states[0] == -1).all())
        self.assertTrue(torch.equal(states[1, 0], reference[0, 0]))

    def test_unknown_and_coincident_station(self):
        self.targets["gt"][0, 2, 0] = float("nan")
        self.targets["valid"][0, 1, 0] = False
        self.assertTrue((view_states(self.obs, self.targets)[0, 0, 0] == -1).all())
        self.obs["centers"][0, 1] = self.obs["centers"][0, 0]
        self.assertTrue((view_states(self.obs, self.targets)[0, 0, :, :, 0] == -1).all())


if __name__ == "__main__":
    unittest.main()
