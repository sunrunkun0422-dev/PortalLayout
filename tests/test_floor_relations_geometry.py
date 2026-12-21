"""Synthetic floor fixtures, independent of trained weights and benchmark labels."""

import pytest
import torch

from portallayout.geometry.floor_relations import refine


def _pair(gap=0.33, single=False, dtype=torch.double):
    def arr(value):
        return torch.tensor(value, dtype=dtype)

    x = 2.0 + gap
    vertices = arr([[0, 0], [2, 0], [2, 2], [0, 2], [x, 0], [x + 2, 0], [x + 2, 2], [x, 2]])
    centers = arr([[1.0, 1.0], [x + 1, 1.0]])
    rays = arr([[[1.0, -0.4], [1.0, 0.5]], [[-1.0, -0.1], [-1.0, 0.55]]])
    g = dict(
        xy=vertices,
        next=torch.tensor([1, 2, 3, 0, 5, 6, 7, 4]),
        prev=torch.tensor([3, 0, 1, 2, 7, 4, 5, 6]),
        room=torch.arange(2).repeat_interleave(4),
        single=torch.tensor([False, single]),
        centers=centers,
        camera_room=torch.arange(2),
        wall_pairs=torch.tensor([[1, 7]]),
        portals=torch.tensor([1, 7]),
        origins=centers,
        rays=rays / rays.norm(dim=-1, keepdim=True),
        portal_pairs=torch.tensor([[0, 1]]),
        room_pairs=torch.tensor([[0, 1]]),
    )
    p = dict(
        reliability=arr([0.1] * 8),
        wall_prob=arr([0.8]),
        wall_sigma=arr([0.09]),
        thickness=arr([0.13]),
        portal_prob=arr([0.73]),
        conflict=arr([0.85]),
        share=arr([0.75]),
    )
    return g, p


def test_world_gap_and_identity():
    g, p = _pair()
    xy = refine(g, p, active="W")["xy"]
    assert 0.13 < xy[7, 0] - xy[1, 0] < 0.16
    assert torch.equal(xy[[0, 3, 5, 6]], g["xy"][[0, 3, 5, 6]])
    assert torch.equal(refine(g, p, active="")["xy"], g["xy"])
    assert torch.equal(refine(g, p, active="O")["xy"], g["xy"])
    for k in ("room_pairs", "wall_pairs", "portal_pairs"):
        g[k] = g[k][:0]
    assert torch.equal(refine(g, {})["xy"], g["xy"])


def test_finite_portal_and_disabled_gate():
    g, p = _pair()
    assert refine(g, p, active="P")["xy"][1, 0] < 1.99
    p["portal_prob"].zero_()
    assert torch.equal(refine(g, p, active="P")["xy"], g["xy"])
    p["portal_prob"].fill_(0.8)
    for v in ([0.1, 1.0], [0.0, 1.0], [-1.0, 0.0]):
        g["rays"][0, 0] = g["xy"].new_tensor(v)
        assert torch.equal(refine(g, p, active="P")["xy"], g["xy"])


@pytest.mark.parametrize("term", ["W", "P", "O", "WPO"])
def test_equivariant(term):
    g, p = _pair(-0.17, single=True)
    out = refine(g, p, active=term)["xy"]
    angle = torch.tensor(0.67, dtype=torch.double)
    c, s = angle.cos(), angle.sin()
    rotation = torch.tensor([[c, -s], [s, c]])
    shift = torch.tensor([31.0, -7.0])
    for k in ("xy", "origins", "centers"):
        g[k] = g[k] @ rotation + shift
    g["rays"] = g["rays"] @ rotation
    result = refine(g, p, active=term)["xy"]
    torch.testing.assert_close(result, out @ rotation + shift, atol=1e-7, rtol=1e-9)


@pytest.mark.parametrize(
    "term,names,gap",
    [
        ("W", ("reliability", "wall_prob", "wall_sigma", "thickness"), 0.3),
        ("P", ("portal_prob",), 0.2),
        ("O", ("conflict", "share"), -0.167),
    ],
)
def test_five_step_gradients(term, names, gap):
    g, p = _pair(gap)
    # Keep discrete closest-segment choices away from corner ties.
    g["xy"][4:, 1] += 0.27
    args = tuple(p[k].requires_grad_() for k in names)

    def solve(*args):
        return refine(g, dict(p, **dict(zip(names, args))), active=term)["xy"]

    xy = solve(*args)
    grads = torch.autograd.grad(xy.square().sum(), args)
    assert all(torch.isfinite(v).all() and v.abs().max() > 0 for v in grads)
    assert torch.autograd.gradcheck(solve, args, eps=1e-6, atol=1e-5, rtol=1e-4)
    assert not refine(g, p, active=term, detach=True)["xy"].requires_grad


def test_overlap_motion_responsibility():
    g, p = _pair(-0.174)
    p["share"].fill_(1.0)
    result = refine(g, p, active="O")
    assert result["xy"][1, 0] < 1.98
    assert torch.equal(result["xy"][4:], g["xy"][4:])
    p["share"].zero_()
    result = refine(g, p, active="O")
    assert result["xy"][7, 0] > g["xy"][7, 0]
    assert torch.equal(result["xy"][:4], g["xy"][:4])


def test_backtracking_retains_initially_covered_cameras():
    g, p = _pair(-0.25)
    g["centers"] = torch.tensor([[1.9999, 1.0], [5.0, 1.0]], dtype=torch.double)
    out = refine(g, p, active="W")
    assert out["rejected"] == out["camera_misses"] == 1
    assert torch.equal(out["xy"], g["xy"])


def test_dense_single_rigid_motion_cap():
    g, p = _pair(-0.8, single=True, dtype=torch.float32)
    theta = torch.arange(256) * torch.pi / 128.0
    ring = torch.stack((theta.cos(), theta.sin()), dim=1) + g["centers"][1]
    g["xy"] = torch.cat((g["xy"][:4], ring))
    ids = torch.arange(4, 260)
    for k, d in (("prev", 1), ("next", -1)):
        g[k] = torch.cat((g[k][:4], ids.roll(d)))
    g["room"] = torch.cat((g["room"][:4], torch.ones(256, dtype=torch.long)))
    g["wall_pairs"][0, 1] = 132
    p["reliability"] = g["xy"].new_full((260,), 0.8)
    p["conflict"].requires_grad_()
    moved = refine(g, p, active="WO")["xy"][4:] - ring
    torch.testing.assert_close(moved, moved[0].expand_as(moved), rtol=1e-4, atol=1e-6)
    assert 0.0 < moved[0].norm() <= 0.200001
    assert torch.isfinite(torch.autograd.grad(moved.sum(), p["conflict"])[0]).all()


def test_shared_angle_ablation():
    g, p = _pair()
    p["portal_prob"].requires_grad_()
    out = refine(g, p, active="WP", release_angle=True)
    a, b = out["xy"][1] - out["xy"][0], out["xy"][5] - out["xy"][4]
    assert torch.det(torch.stack([a, b])).abs() < 1e-9
    assert torch.isfinite(torch.autograd.grad(out["xy"].sum(), p["portal_prob"])[0]).all()
