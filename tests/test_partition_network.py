"""Tests use synthetic posed ERP rays only; no datasets or checkpoints required."""
import math

import torch

from portallayout.partition.network import PartitionNet, _scores, augment


def _batch(n=2):
    torch.manual_seed(91)
    b, v, r = n, 5, 256
    shape = (b, v, r)
    theta = torch.arange(r) * (2 * math.pi / r)
    rays = torch.stack((theta.cos(), theta.sin()), -1).expand(*shape, 2)
    centers = torch.tensor([[2., 3.], [2., 6.], [6., 5.], [6., 3.], [0., 0.]])
    region = torch.zeros((b, 2, 256, 256))
    region[:, 0, 20:230, 20:128] = 1.
    region[:, 1, 20:230, 128:230] = 1.
    return dict(features=torch.randn(*shape, 128).half(), rays=rays,
                centers=centers[None].expand(b, v, 2).clone(),
                valid=torch.tensor([[True, True, True, True, False]]).expand(b, -1).clone(),
                origin=torch.zeros(b, 2), span=torch.full((b,), 8.),
                near=torch.rand(shape) + 1., far=torch.rand(shape) + 3.,
                depth=torch.rand(shape) + 2., opening=torch.rand(shape),
                region=region, union=region.sum(1),
                membership=torch.tensor([[0, 0, 1, 1, -1]]).expand(b, -1).clone(),
                endpoints=torch.tensor([[[4., 3.], [4., 5.]]]).expand(b, -1, -1).clone(),
                supervised=torch.arange(b) == 0)


def _observations(data):
    return {k: v for k, v in data.items()
            if k not in {"endpoints", "membership", "supervised", "region", "union"}}


def test_training_and_permutations():
    data = _batch()
    model = PartitionNet()
    pred = model(_observations(data))
    assert pred["region"].shape == (2, 2, 256, 256)
    assert pred["camera"].shape == (2, 5, 2)
    assert pred["endpoints"].shape == (2, 2, 2)
    objective, _ = model.loss(data, pred)
    assert torch.isfinite(objective)
    objective.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.no_grad():
        total, _ = model.loss(data, pred)
        data["membership"][:, :4] = 1 - data["membership"][:, :4]
        data["region"] = data["region"].flip(1)
        data["endpoints"] = data["endpoints"].flip(1)
        swapped, _ = model.loss(data, pred)
        torch.testing.assert_close(total, swapped)
        data["region"][1] = float("nan")
        data["endpoints"][1] = float("nan")
        data["membership"][1] = -1
        data["union"][0] = float("nan")
        hidden, _ = model.loss(data, pred)
        torch.testing.assert_close(total, hidden)


def test_ablation_and_invalid_view_isolation():
    data = _batch(1)
    model = PartitionNet(False, False, False, False).eval()
    with torch.no_grad():
        pred = model(data)
        loss, logs = model.loss(data, pred)
        assert torch.isfinite(loss)
        assert logs["boundary"] == logs["camera"] == 0
        del data["opening"], data["features"]
        data["centers"][0, -1] = float("nan")
        for name in ("rays", "near", "far", "depth"):
            data[name] = data[name].roll(42, 2)
            data[name][0, -1] = float("nan")
        other = model(_observations(data))
        for name in pred:
            torch.testing.assert_close(pred[name], other[name], atol=1e-5, rtol=1e-5)


def test_dihedral_transform_and_dropout():
    batch = _batch(1)
    initial = batch["rays"].clone()
    for _ in range(12):
        obs = augment(batch)
        assert 3 <= obs["valid"].sum() <= 4
        x, y = (obs["centers"][0, :4] * 32).long().unbind(-1)
        assert obs["region"][0, obs["membership"][0, :4], y, x].all()
        torch.testing.assert_close(obs["union"], obs["region"].sum(1))
        torch.testing.assert_close(obs["rays"].norm(dim=-1), torch.ones_like(obs["depth"]))
    torch.testing.assert_close(initial, batch["rays"])


def test_feasibility_respects_station_counts():
    valid = torch.tensor([[True] * 4, [True, True, True, False], [True] * 4])
    logits = torch.zeros((3, 4, 2))
    logits[2, :2, 0] = 100
    logits[2, 2:, 1] = 100
    confidence, feasible = _scores(logits, valid)
    torch.testing.assert_close(feasible, torch.tensor([6. / 16., 0., 1.]))
    torch.testing.assert_close(confidence, torch.tensor([.5, .5, 1.]))
