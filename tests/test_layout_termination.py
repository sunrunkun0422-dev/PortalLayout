"""CPU checks for the frozen-input depth-grid study."""
import math
import unittest

import torch

from portallayout.models.layout_termination import (
    LayoutTermination, _consistency, _project, _sample, _soft_nll, event_log_probs,
)


def observations(views=3, width=16):
    theta = torch.arange(width) * (2*math.pi/width)
    grid = torch.cat((.05 + .10*torch.arange(10), 1. + .25*torch.arange(60),
                      16. + .5*torch.arange(10)))
    rays = torch.stack((theta.cos(), theta.sin()), -1).expand(1, views, width, 2)
    near = torch.ones(1, views, width)
    return dict(near=near, far=3*near, prob=torch.rand_like(near),
                centers=torch.randn(1, views, 2), rays=rays, grid=grid,
                corr=torch.rand(1, views, width, 80, views-1, 5).half(),
                visual=torch.randn(1, views, width, 32).half())


class LayoutTerminationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_heads_reproduce_shared_prior_before_training(self):
        prior = torch.randn(5, 80)
        for ordered in (False, True):
            stop, through, unpassed = event_log_probs(torch.zeros(5, 80, 4), prior, ordered)
            torch.testing.assert_close(stop.exp(), prior.softmax(-1))
            torch.testing.assert_close(through.exp().sum(-1) + unpassed.exp(), torch.ones(5))

    def test_two_state_mass_matches_scalar_recurrence(self):
        raw = torch.randn(7, 12, 4, dtype=torch.float64)
        prior = torch.randn(7, 12, dtype=torch.float64)
        stop, cross, no_cross = event_log_probs(raw, prior, True)
        u, v = torch.ones_like(prior[:, 0]), torch.zeros_like(prior[:, 0])
        direct = torch.zeros_like(v)
        for k in range(prior.size(-1)-1):
            x = raw[:, k].clone()
            log_odds = prior[:, k] - prior[:, k+1:].logsumexp(-1)
            x[:, 1] -= 4.
            x[:, 2] += log_odds + math.log1p(math.exp(-4.))
            a, b, c = x[:, :3].softmax(-1).unbind(-1)
            e = (x[:, 3] + log_odds).sigmoid()
            torch.testing.assert_close(stop[:, k].exp(), u*c + v*e)
            torch.testing.assert_close(cross[:, k].exp(), u*b)
            direct = direct + u*c
            u, v = u*a, v*(1-e) + u*b
        torch.testing.assert_close(stop[:, -1].exp(), u+v)
        torch.testing.assert_close(no_cross.exp(), direct+u)

    def test_crossing_first_bin_cannot_terminate_that_bin(self):
        raw = torch.zeros(1, 5, 4)
        raw[0, 0, 1] = 40.
        raw[:, :, 3] = 40.
        prior = torch.zeros(1, 5)
        stop, through, _ = event_log_probs(raw, prior, True)
        self.assertGreater(through[0, 0].exp().item(), .9999)
        self.assertLess(stop[0, 0].exp().item(), .0001)
        self.assertGreater(stop[0, 1].exp().item(), .9999)

    def test_no_cross_degenerates_to_direct_stopping(self):
        raw = torch.zeros(1, 7, 4)
        raw[..., 1] = -50.
        raw[..., 2] -= math.log1p(math.exp(-4.))
        prior = torch.randn(1, 7)
        stop, _, no_cross = event_log_probs(raw, prior, True)
        torch.testing.assert_close(stop.exp(), prior.softmax(-1))
        torch.testing.assert_close(no_cross.exp(), torch.ones(1))

    def test_projection_neighbour_order_and_wrap(self):
        obs = observations()
        obs["centers"].zero_()
        start, col, _, _, _ = _project(obs["centers"], obs["rays"],
                                      obs["grid"].expand(1, 3, 16, -1))
        self.assertEqual((start//16).reshape(3, 2).tolist(), [[1, 2], [0, 2], [0, 1]])
        values = torch.arange(48.).reshape(1, 3, 16, 1)
        interp = _sample(values, start, torch.full_like(col, -.5))
        torch.testing.assert_close(interp[0, 2, 0, 0, :, 0], torch.tensor([7.5, 23.5]))

    def test_soft_nll_handles_unequal_distances_and_outliers(self):
        grid = torch.tensor([.05, .15, .4])
        probs = torch.tensor([[.25, .25, .5]]).log().expand(3, -1)
        targets = torch.tensor([.001, .275, 21.])
        actual = _soft_nll(probs, grid, targets)
        torch.testing.assert_close(actual, torch.log(torch.tensor([4., math.sqrt(8), 2.])))

    def test_label_isolation_azimuth_roll_and_duplicate_station(self):
        obs = observations()
        net = LayoutTermination("Z6").eval()
        obs["centers"].zero_()
        with torch.no_grad():
            pred = net(obs)
            self.assertFalse(pred["supported"].any())
            valid = torch.ones_like(obs["near"], dtype=torch.bool)
            self.assertEqual(_consistency(obs, obs["near"], valid, obs["far"]).item(), 0.)
            obs["gt"] = torch.full_like(obs["near"], float("nan"))
            torch.testing.assert_close(pred["depth"], net(obs)["depth"])
            for k in ("near", "far", "prob", "corr", "visual", "rays"):
                obs[k] = obs[k].roll(7, dims=2)
            torch.testing.assert_close(net(obs)["depth"], pred["depth"].roll(7, dims=2))

    def test_all_arms_gradients_and_unknown_supervision(self):
        obs = observations()
        for arm in ("Z1", "Z2", "Z3", "narrow", "shift", "Z4", "Z5", "Z6"):
            net = LayoutTermination(arm)
            out = net(obs)
            gt = torch.rand_like(obs["near"])*5
            gt[..., 0] = float("nan")
            crossing = torch.full_like(gt, float("nan"))
            crossing[..., 3] = .001
            tag = torch.full_like(gt, -1)
            tag[..., 3:5] = torch.tensor([1., 0.])
            states = torch.randint(-1, 3, obs["corr"].shape[:-1])
            targets = dict(obs, gt=gt, valid=gt.isfinite(), continuation=tag,
                           crossing=crossing, states=states)
            torch.testing.assert_close(out["stop_mass"].sum(-1), torch.ones_like(gt))
            losses = net.loss(out, targets)
            losses["total"].backward()
            self.assertTrue(all(t.ndim == 0 and t.isfinite() for t in losses.values()))
            self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters() if p.grad is not None))
            if arm in ("Z5", "Z6"):
                missing = net.loss(out, dict(targets, continuation=tag.fill_(-1), states=states.fill_(-1)))
                self.assertEqual(missing["state"].item(), 0.)
                self.assertEqual(missing["crossing"].item(), 0.)


if __name__ == "__main__":
    unittest.main()
