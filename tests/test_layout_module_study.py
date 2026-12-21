import unittest

import numpy as np

from portallayout.continuation import module_study, wall_sweep
from portallayout.evaluation import layout_module_stats as stats


class WallStudy(unittest.TestCase):
    def test_pixel_centres_both_handedness_and_height(self):
        for direction in (-1, 1):
            theta = direction * np.arange(8) * np.pi / 4
            rays = np.stack([np.cos(theta), np.sin(theta)], -1)
            x, y = wall_sweep.project(rays, np.zeros(2), rays, 1., np.array([0., 1., 2.]), (4, 8))
            np.testing.assert_allclose(x, np.arange(8), atol=1e-6)
            np.testing.assert_allclose(y, np.tile([2.5, 1.5, .5], (8, 1)), atol=1e-6)

    def test_horizontal_seam_no_vertical_wrap(self):
        image = np.zeros((2, 4, 3), np.float32)
        image[0, -1] = 4.
        image[1] = 12.
        result = wall_sweep.sample(image, np.array([[-.5]], np.float32),
                                   np.array([[[-.5, 2]]], np.float32))
        np.testing.assert_allclose(result[0, 0, :, 0], [2., 12.])

    def test_true_height_hypothesis_on_textured_plane(self):
        # Cameras at (0, 0) and (0, 1). The wall x=2 intersects the first ray at d=2.
        h, w = 256, 512
        angle = (np.arange(w)+.5)*2*np.pi/w
        rays = np.stack([np.cos(angle), np.sin(angle)], -1)
        z = np.tan((.5-(np.arange(h)+.5)/h)*np.pi)[:, None]
        images = []
        for cy in (0, 1):
            wy = cy + 2*np.tan(angle)
            wz = z * (2/np.cos(angle))
            images.append(np.stack([np.broadcast_to(wy, wz.shape), wz, wz+wy], -1).astype("f"))
        pred = wall_sweep.hypotheses(images, np.array([[0, 0], [0, 1]]), np.stack([rays]*2), [1.4]*2)
        np.testing.assert_allclose(pred["wide"][0, [0, -1]], [2., 2.])

    def test_attribution_excludes_invalid_labels(self):
        s = dict(gt=np.array([[1., 2., 3.]]), valid=np.array([[True, False, True]]),
                 near=np.array([[.5, .5, 3.]]), far=np.array([[.5, .5, 4.]]))
        rows = list(wall_sweep.score("uid", {"wide": np.array([[1.25, 2., 2.]])}, s))
        self.assertEqual([r["n"] for r in rows], [2, 1, 1])
        self.assertEqual([r["wide"] for r in rows], [1, 1, 1])

    def test_missing_seed_is_not_zero(self):
        rows = [dict(uid="1/f/r", views="2", seed=str(i), B="0.7", T1="0.5") for i in [123, 3407]]
        r = next(stats.fit_effects(rows))
        self.assertEqual((r["total"], r["valid"], r["delta"]), (1, 0, None))

    def test_missing_candidates_stay_missing(self):
        index, pred = module_study.select([dict(status="failed")], {}, None, None)
        self.assertEqual((index, pred), (-1, None))

    def test_interaction_uses_same_room(self):
        rows = [dict(dataset="zind", group="h/f", room="r", available="4", draw="0",
                     shape="complex", arm=k, iou2d=v) for k, v in
                zip(("B1", "C1", "B2", "C2"), (.6, .61, .71, .76))]
        out = {r["name"]: r for r in stats.interaction(rows)}
        self.assertAlmostEqual(out["4+/interaction"]["delta"], .04)


if __name__ == "__main__":
    unittest.main()
