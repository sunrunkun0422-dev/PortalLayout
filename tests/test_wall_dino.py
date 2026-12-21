"""CPU-only checks of the S2 cubemap and cache axes, independent of pretrained weights."""
import math
import unittest

import torch

from portallayout.continuation import wall_dino as dino


class DinoCubeTest(unittest.TestCase):
    def test_pixel_centres_round_trip_on_all_six_faces(self):
        side = 7
        u, v = dino.face_uv(torch.device("cpu"), side)
        grid = dino.cube_grid(u, v, side)
        x = (torch.arange(side)+.5)*2/side-1
        y = (torch.arange(6*side)+.5)*2/(6*side)-1
        torch.testing.assert_close(grid[..., 0], x.expand(6, side, side))
        torch.testing.assert_close(grid[..., 1], y.reshape(6, side, 1).expand(6, side, side))

    def test_cardinal_axes_seam_and_face_border(self):
        atlas = torch.arange(6.).view(6, 1, 1).expand(6, 7, 7).reshape(1, 1, 42, 7)
        u = torch.tensor([.75, .25, .5, .5, .5, 0., 1., .5, .5])[None, None]
        v = torch.tensor([.5, .5, 1., 0., .5, .5, .5, .751, .249])[None, None]
        values = dino.sample_cube(atlas, u, v)
        torch.testing.assert_close(values.flatten(), torch.tensor([0., 1., 2., 3., 4., 5., 5., 2., 3.]))

    def test_partner_order_and_depth_chunks(self):
        patch = torch.zeros((3, 6, 32, 5, 5))
        patch[0, :, 0] = patch[2, :, 0] = 1
        patch[1, :, 1] = 1
        theta = torch.arange(8) * (math.pi / 4)
        rays = torch.stack((theta.cos(), theta.sin()), -1).expand(3, 8, 2)
        centers = torch.tensor([[0., 0., 1.5], [.5, .8, 1.4], [-1., .3, 1.2]])
        visual, corr = dino.correlate(patch.flatten(0, 1), centers, rays, channels=32,
                                      grid=[.05, .5, 3.25], chunk=2)
        self.assertEqual(visual.shape, (3, 8, 32))
        self.assertEqual(visual.dtype, torch.float16)
        self.assertEqual(corr.shape, (3, 8, 3, 2, 5))
        expected = torch.tensor([[0, 127], [0, 0], [127, 0]], dtype=torch.int8)
        torch.testing.assert_close(corr, expected[:, None, None, :, None].expand_as(corr))


if __name__ == "__main__":
    unittest.main()
