"""Synthetic graph, loss and LM integration checks, with no image or data cache."""

import pytest
import torch

from portallayout.datasets.floor_relations import DIMS
from portallayout.geometry.floor_relations import refine
from portallayout.losses import floor_relations as loss
from portallayout.models.floor_relations import (
    FloorRelations,
    constraints,
    portal_distribution,
    symmetric,
)


def _example(empty=False, isolated=False):
    gen = torch.Generator().manual_seed(230)
    g = dict(
        xy=torch.tensor(
            [
                [0.0, 0.0],
                [2.0, 0.0],
                [2.0, 2.0],
                [0.0, 2.0],
                [2.32, 0.0],
                [4.0, 0.0],
                [4.0, 2.0],
                [2.32, 2.0],
            ]
        ),
        room=torch.arange(2).repeat_interleave(4),
        single=torch.zeros(2, dtype=torch.bool),
        next=torch.tensor([1, 2, 3, 0, 5, 6, 7, 4]),
        prev=torch.tensor([3, 0, 1, 2, 7, 4, 5, 6]),
        room_pairs=torch.tensor([[0, 1]]),
        wall_pairs=torch.tensor([[1, 7]]),
        portal_pairs=torch.tensor([[0, 1]]),
        portals=torch.tensor([1, 7]),
        origins=torch.tensor([[1.0, 1.0], [3.0, 1.0]]),
        centers=torch.tensor([[1.0, 1.0], [3.0, 1.0]]),
        camera_room=torch.arange(2),
        rays=torch.tensor([[[1.0, -0.3], [1.0, 0.4]], [[-1.0, 0.3], [-1.0, -0.4]]]),
    )
    g["rays"] = torch.nn.functional.normalize(g["rays"], dim=-1)
    counts = dict(room=2, wall=8, portal=2)
    for k, n in DIMS.items():
        g[k] = torch.randn(1 if "pair" in k else counts[k.split("_")[0]], n, generator=gen)
    g["room_visual"] = torch.randn(2, 32, generator=gen)
    g["wall_visual"] = torch.randn(8, 34, generator=gen)
    if empty or isolated:
        g = {
            k: (
                v[:0]
                if empty or "pair" in k or k.startswith("portal") or k in ("origins", "rays")
                else v
            )
            for k, v in g.items()
        }
    g["keys"] = [] if empty else ["A", "B"]
    return g


def _targets(g, unknown=False):
    keys = dict(
        wall_prob="wall_pairs",
        thickness="wall_pairs",
        portal_prob="portal_pairs",
        reliability="xy",
        conflict="room_pairs",
        share="room_pairs",
    )
    y = dict(wall_prob=1.0, thickness=0.1, portal_prob=1.0, reliability=0.05, conflict=0.0, share=-1.0)
    return {key: torch.full((len(g[ref]),), -1.0 if unknown else y[key]) for key, ref in keys.items()}


@pytest.mark.parametrize("empty", [False, True])
def test_no_relations_or_no_rooms(empty):
    g = _example(empty=empty, isolated=True)
    model = FloorRelations()
    pred = model(g)
    assert pred["portal_direction"].shape == (0, 2)
    assert pred["wall_prob"].shape == (0,)
    assert torch.equal(refine(g, pred)["xy"], g["xy"])
    value = sum(loss.supervised(g, pred, _targets(g, unknown=True), 3).values())
    assert value.item() == 0.0
    value.backward()
    assert all(t.grad is None or (t.grad == 0).all() for t in model.parameters())


@pytest.mark.parametrize("propagate", [True, False])
def test_pair_reversal_changes_only_asymmetric_predictions(propagate):
    g = _example()
    model = FloorRelations(propagate).eval()
    reversed_graph = dict(g)
    for t in ("room", "wall", "portal"):
        reversed_graph[t + "_pairs"] = g[t + "_pairs"].flip(1)
        reversed_graph[t + "_pair_features"] = symmetric(g, t)
    a, b = model(g), model(reversed_graph)
    for key in a:
        target = (
            1.0 - a[key] if key == "share" else a[key].flip(1) if key == "portal_direction" else a[key]
        )
        torch.testing.assert_close(b[key], target, atol=1.0e-6, rtol=1.0e-5)
    assert (0.02 <= a["reliability"]).all() and (a["reliability"] <= 0.50).all()
    assert (0 <= a["thickness"]).all() and (a["thickness"] <= 0.50).all()


def test_mutual_assignment_and_unknown_null_supervision():
    g = dict(portals=torch.arange(4), portal_pairs=torch.tensor([[0, 1], [0, 2]]))
    score = torch.tensor([4.0, 3.0], requires_grad=True)
    null = torch.zeros(4, requires_grad=True)
    p = portal_distribution(g, score, null)
    assigned = torch.zeros(4).index_add(0, g["portal_pairs"].flatten(), p["portal_direction"].flatten())
    torch.testing.assert_close(assigned + p["no_match"], torch.ones(4))
    assert p["portal_prob"][0] > 0 and p["portal_prob"][1] == 0 and p["no_match"][3] == 1
    unknown = loss._opening(g, p, torch.tensor([-1.0, -1.0]))
    grads = torch.autograd.grad(unknown, (score, null), retain_graph=True)
    assert unknown == 0 and all(torch.equal(v, torch.zeros_like(v)) for v in grads)
    negative = loss._opening(g, p, torch.tensor([0.0, 0.0]))
    assert negative > 0
    assert torch.autograd.grad(negative, null)[0][0] < 0


def test_supervised_stages_and_fixed_controls():
    torch.manual_seed(2)
    model = FloorRelations().eval()
    g = _example()
    p = model(g)
    labels = _targets(g)
    first = loss.supervised(g, p, labels, 1)
    second = loss.supervised(g, p, labels, 2)
    assert set(first) == {"wall", "gap", "anchor"}
    assert set(second) - set(first) == {"opening", "conflict"}
    sum(second.values()).backward()
    for layer in (
        model.nodes["portal"],
        model.visual["room"],
        model.visual["wall"],
        model.heads["wall"],
        model.dust,
        model.reliability,
    ):
        grad = next(layer.parameters()).grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    fixed = constraints(g, p, mode="fixed")
    assert not fixed["wall_prob"].requires_grad and fixed["thickness"].item() == pytest.approx(0.12)
    assert constraints(g, p, mode="weights")["wall_sigma"] is p["wall_sigma"]
    assert constraints(g, p, mode="relations")["wall_prob"] is p["wall_prob"]


def test_geometry_loss_reaches_relation_head_and_respects_detach():
    torch.manual_seed(4)
    model = FloorRelations().eval()
    g = _example()
    p = model(g)
    a, b = g["xy"].chunk(2)
    static = {"S": a + torch.tensor([0.0, 2.5])}
    ref = {"A": a, "B": b - 0.08, "no_view": a + 6.0, **static}
    inner = {"A": torch.tensor([[2.0, 0.5], [2.0, 1.0]]), "B": torch.tensor([[2.24, 0.75]])}
    out = refine(g, p, active="W")
    objective = loss.geometry(g, out["xy"], ref, inner, static)
    assert torch.isfinite(objective)
    objective.backward()
    grad = model.heads["wall"][-1].weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    frozen = refine(g, p, active="W", detach=True)
    assert not loss.geometry(g, frozen["xy"], ref, inner, static).requires_grad
    assert torch.equal(frozen["xy"], out["xy"])


def test_geometry_no_inner_and_empty_floor():
    g = _example()
    xy = g["xy"].requires_grad_()
    a, b = xy.detach().chunk(2)
    ref = {"A": a, "B": b}
    value = loss.geometry(g, xy, ref, {}, {})
    gradient = torch.autograd.grad(value, xy)[0]
    assert torch.isfinite(gradient).all()
    assert loss.geometry(_example(empty=True), xy[:0], ref, {}, {}).item() == 0.0
