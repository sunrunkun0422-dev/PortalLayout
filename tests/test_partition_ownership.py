"""Synthetic observations exercise finite cuts, visibility and solve parity."""
import numpy as np
import pytest

from portallayout.partition import ownership


def test_remote_point_requires_uncrossed_opposite_support():
    cams = np.array([[-1., 0.], [1., 0.]])
    rays = np.array([[[1., 0.], [0., 1.]], [[1., 0.], [0., 1.]]])
    depth = np.array([[3., 4.], [1., 3.]])
    labels = np.array([0, 1])
    seg = np.array([[0., -1.], [0., 1.]])
    out, weight, stats = ownership.assign(cams, rays, depth, labels, seg)
    np.testing.assert_allclose(out, [[1., 4.], [1., 3.]])
    assert stats["supported"] == stats["stopped"] == 1 and np.all(weight == 1)
    other, _, _ = ownership.assign(cams, rays, depth, 1 - labels, seg[::-1])
    np.testing.assert_array_equal(other, out)
    depth[1, 0] += .3
    out, weight, stats = ownership.assign(cams, rays, depth, labels, seg)
    np.testing.assert_array_equal(out, depth)
    assert weight[0, 0] == .1 and stats["downweighted"] == 1
    hard, weight, _ = ownership.assign(cams, rays, depth, labels, seg, "hard")
    assert hard[0, 0] == 1 and np.all(weight == 1)


def test_crossing_extension_or_unconfirmed_same_side_is_ignored():
    rays = np.array([[[1., 0.]], [[1., 0.]]])
    cams = np.array([[-1., 2.], [-1., 0.]])
    depth = np.array([[3.], [3.]])
    seg = np.array([[0., -1.], [0., 1.]])
    output, weights, _ = ownership.assign(cams, rays, depth, np.array([0, 1]), seg)
    np.testing.assert_array_equal(output, depth)
    np.testing.assert_allclose(weights[:, 0], [1., .1])
    # Two lines going through the cut to the same point cannot confirm one another.
    cams[0, 1] = 0.
    output, weights, stats = ownership.assign(cams, rays, depth, np.array([0, 1]), seg)
    assert not stats["supported"] and np.all(weights == .1)


def synthetic():
    centers = np.array([[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]])
    ang = np.arange(256) * np.pi / 128
    rays = np.tile(np.column_stack([np.cos(ang), np.sin(ang)]), (4, 1, 1))
    square = np.array([[-2., -2.], [-2., 2.], [2., 2.], [2., -2.]])
    depth = np.min([ownership.verify.radial._segment_hits(centers[:, None], rays, np.array([a, b]))
                    for a, b in zip(square, np.roll(square, 1, axis=0))], axis=0)
    return dict(centers=centers, near=depth, far=depth, depth=depth, rays=rays,
                prob=np.zeros_like(depth), opening_mask=np.zeros_like(depth, bool),
                ceiling=np.full(4, 2.6), polygon=object(), gt=object())


@pytest.mark.parametrize("policy", ["old", "owned", "hard"])
def test_same_solver_budget_without_label_fields(monkeypatch, policy):
    obs = synthetic()
    original = ownership.verify.geometry.solve
    calls = []

    def trace(local, *args):
        calls.append(len(local["centers"]))
        assert "polygon" not in local and "gt" not in local
        return original(local, *args)

    monkeypatch.setattr(ownership.verify.geometry, "solve", trace)
    truth = [[0., -2.], [0., 2.]]
    geom, stats = ownership.fit(obs, 123, [0, 0, 1, 1], truth, policy)
    assert geom.is_valid and len(calls) == stats["extra_solves"] == 2
    assert calls == [2, 2]
    if policy == "owned":
        assert stats["supported"] > 0 and stats["overlap"] < .1
    for cut, member, reason in ((truth, [0, 0, 0, 1], "insufficient_distinct_centers"),
                                ([[0., 0.], [0., 0.]], [0, 0, 1, 1], "degenerate_segment")):
        result, stats = ownership.fit(obs, 123, member, cut, policy)
        assert result is None and stats["reason"] == reason and stats["extra_solves"] == 0
    assert calls == [2, 2]


def test_oracle_extracts_only_side_ids_and_finite_edge():
    room = dict(graph=dict(cuts=[dict(valid=True, edge_ids=[0], sides=[["a"], ["b"]])],
                           side_openings=[dict(xy=[[1., 2.], [1., 3.]])], pairs=[[0, 1]]),
                panos={"p": dict(region="a"), "q": dict(region="b")})
    labels, edge = ownership.oracle_pair(room, ["q", "p"])
    assert labels == [1, 0] and edge == [[1., 2.], [1., 3.]]
