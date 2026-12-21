"""Counterfactual controls on fixed feasible candidate graphs."""

import pytest
import torch

from portallayout.evaluation.relation_controls import oracle, oracle_positions, shuffle


def graph():
    pairs = torch.tensor([[0, 2], [1, 3], [0, 3], [1, 2], [1, 4]])
    direction = torch.tensor([[0.8, 0.9], [0.7, 0.6], [0.05, 0.1], [0.1, 0.05], [0.05, 0.08]])
    score = direction.prod(1).sqrt()
    g = dict(portal_pairs=pairs, wall_pairs=pairs.clone(), portals=torch.arange(5))
    p = dict(
        portal_prob=torch.where((direction > 0.5).all(1), score, 0.0),
        portal_direction=direction,
        portal_score=score,
        no_match=torch.ones(5).index_add(0, pairs.flatten(), -direction.flatten()),
        thickness=torch.arange(1.0, 6.0) * 0.1,
        wall_sigma=torch.arange(5.0) * 0.05 + 0.01,
        wall_prob=torch.tensor([0.0, 0.9, 0.0, 0.4, 0.6]),
    )
    return g, p


def test_portal_shuffle_mutual_accepted_only():
    g, p = graph()
    h, q, count = shuffle(g, p, "portal", 17)
    assert count == 2 and torch.equal(g["portal_pairs"], h["portal_pairs"])
    assert (q["portal_prob"] > 0).tolist() == [False, False, True, True, False]
    assert (p["portal_prob"] > 0).tolist() == [True, True, False, False, False]
    torch.testing.assert_close(q["portal_prob"].sort().values, p["portal_prob"].sort().values)
    assert torch.equal((q["portal_direction"] > 0.5).all(1), q["portal_prob"] > 0)
    assert q["no_match"][4] == 1.0
    full = q["no_match"].index_add(0, g["portal_pairs"].flatten(), q["portal_direction"].flatten())
    torch.testing.assert_close(full, torch.ones_like(full))
    torch.testing.assert_close(q["portal_score"], q["portal_direction"].prod(1).sqrt())


def test_portal_impossible_and_conflicting_assignments():
    g, p = graph()
    p["portal_prob"][1] = 0
    assert shuffle(g, p, "portal", 8)[2] == 0
    p["portal_prob"][2] = 0.7
    with pytest.raises(ValueError, match="one-to-one"):
        shuffle(g, p, "portal", 8)


def test_wall_shuffle_moves_payload_not_endpoints():
    g, p = graph()
    pairs = g["wall_pairs"].clone()
    h, q, changed = shuffle(g, p, "wall", 23)
    assert torch.equal(pairs, h["wall_pairs"]) and changed == 3

    def payload(d):
        return sorted(zip(*(d[k].tolist() for k in ("wall_prob", "thickness", "wall_sigma"))))

    assert payload(q) == payload(p)
    assert torch.equal(q["wall_prob"], shuffle(g, p, "wall", 23)[1]["wall_prob"])
    assert not torch.equal(p["wall_prob"], q["wall_prob"])
    p["wall_prob"].zero_()
    assert shuffle(g, p, "wall", 23)[2] == 0


def test_oracle_disables_unknown_and_ambiguous():
    g, p = graph()
    y = dict(
        wall_prob=torch.tensor([1.0, 0.0, -1.0, -1.0, -1.0]),
        portal_prob=torch.tensor([1.0, 1.0, -1.0, 0.0, 1.0]),
    )
    _, w = oracle(g, p, y, {}, "wall")
    assert w["wall_prob"].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert torch.equal(w["thickness"], p["thickness"])
    _, o = oracle(g, p, y, {}, "portal")
    assert o["portal_prob"].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert o["no_match"].tolist() == [0.0, 1.0, 0.0, 1.0, 1.0]
    assert p["portal_prob"][1] > 0


def test_positions_preserve_order_singletons_and_unknown():
    from portallayout.datasets.floor_relations import build_graph

    def box(x, width, single=False):
        return dict(status="ok", single=single, xy=[[x, 0], [x + width, 0], [x + width, 2], [x, 2]])

    rooms = dict(a=box(0, 2.0), b=box(3, 1.0, True), c=box(6, 1.0))
    g = build_graph(rooms, {}, include_singles=True)
    gt = dict(a=box(0, 2.1), b=box(3, 1.1))
    xy = oracle_positions(g, gt)
    torch.testing.assert_close(xy[:4], xy.new_tensor(gt["a"]["xy"]))
    assert torch.equal(xy[4:], g["xy"][4:]) and g["xy"][1, 0] == 2
