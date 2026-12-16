"""Synthetic checks for continuation, ERP geometry and label isolation."""
import math

import pytest
import torch

from .model import ContinuationModel, _consistency, _mean


@pytest.fixture(autouse=True, scope="module")
def small_cpu_batches():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _room(views=3, n=64):
    centers = torch.tensor([[[-1.2, .05], [.125, .04], [1.35, -.02], [.435, -.9]]])[:, :views]
    angles = torch.arange(n) * (2 * math.pi / n) + torch.tensor([.1, -.15, .25, .68])[None, :views, None]
    rays = torch.stack((angles.cos(), angles.sin()), -1)
    gt = ((3. - centers[:, :, None] * rays.sign()) / rays.abs()).amin(-1)
    through = (angles.cos() > .8).float()
    near = gt - .2 - through * .75
    return dict(centers=centers, rays=rays, near=near, far=near + .75, prob=through * .8 + .1,
                gt=gt, continuation=through, valid=torch.ones_like(gt).bool())


@pytest.mark.parametrize("arm", ("T1", "T2", "T3", "T4", "shift"))
def test_arm_losses_and_blind_inference(arm):
    batch = _room(2)
    model = ContinuationModel(arm).eval()
    public = {k: batch[k] for k in ("near", "far", "prob", "centers", "rays")}
    output = model(public)
    for name, value in model(batch).items():
        assert value.shape == batch["gt"].shape
        torch.testing.assert_close(value, output[name])
    assert (output["weight"] > 0).all() and (output["weight"] <= 1).all()
    losses = model.loss(batch, output)
    assert (losses["bce"] > 0) == (arm in ("T3", "T4", "shift"))
    assert (losses["consistency"] > 0) == (arm != "T1")
    if arm in ("T4", "shift"):
        assert (output["weight"] < 1).all()
    else:
        assert (output["weight"] == 1).all()
        assert losses["free_space"] == losses["nll"] == 0
    expected = (losses["depth"] + .5 * losses["bce"] + .2 * losses["consistency"]
                + .1 * losses["free_space"] + .1 * losses["nll"])
    torch.testing.assert_close(losses["total"], expected)
    losses["total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_view_order_and_independent_cyclic_rolls():
    model = ContinuationModel("T4", visual_dim=128).eval()
    batch = _room(4, 256)
    batch["visual"] = torch.randn(1, 4, 256, 128)
    order = [2, 0, 3, 1]
    offsets = (51, -9, 0, 174)

    def transform(x):
        shuffled = x[:, order]
        if x.ndim < 3 or x.size(2) != 256:
            return shuffled
        return torch.stack([v.roll(shift, 1) for v, shift in zip(shuffled.unbind(1), offsets)], 1)

    with torch.no_grad():
        original = model(batch)
        changed = model({k: transform(x) for k, x in batch.items()})
        for k in original:
            torch.testing.assert_close(transform(original[k]), changed[k], rtol=1e-5, atol=1e-5)


def test_unknown_labels_and_invisible_rays():
    model = ContinuationModel("T4")
    batch = _room()
    batch["valid"].fill_(False)
    batch["gt"].fill_(float("nan"))
    batch["continuation"].fill_(-1)
    losses = model.loss(batch, model(batch))
    assert all(x == 0 for x in losses.values())
    losses["total"].backward()
    assert all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None)
    batch = _room()
    batch["continuation"].fill_(-1)
    losses = model.loss(batch, model(batch))
    assert losses["bce"] == 0 and losses["depth"] > 0


def test_common_visibility_and_room_normalization():
    batch = _room()
    gt = batch["gt"]
    args = (batch["centers"], batch["rays"], gt, batch["valid"])
    assert _consistency(*args, gt) < 1e-8
    wrong = gt.clone()
    wrong[:, 0] += .5
    assert _consistency(*args, wrong) > 0
    batch["valid"][:, 1:] = False
    assert _consistency(*args, wrong) == 0
    errors = torch.tensor([[[1., 1.], [3., 8.]], [[6., 6.], [9., 7.]]])
    torch.testing.assert_close(_mean(errors, errors <= 6), torch.tensor(4.))


def test_single_view_arm_is_independent_of_other_stations():
    model = ContinuationModel("T1").eval()
    batch = _room()
    first = model(batch)["depth"][:, 0]
    batch["far"][:, 1:] *= 3
    torch.testing.assert_close(first, model(batch)["depth"][:, 0])


def test_small_batch_can_overfit():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        batch = _room()
        model = ContinuationModel("T4")
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for step in range(30):
            optimizer.zero_grad(set_to_none=True)
            losses = model.loss(batch, model(batch))
            if step == 0:
                initial = losses["total"].item()
            losses["total"].backward()
            optimizer.step()
        assert losses["total"].item() < .6 * initial
