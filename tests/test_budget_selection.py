import numpy as np
import pytest
from shapely.geometry import box

from portallayout.evaluation.budget_selection import score_row
from portallayout.partition import budget_selection as policy
from portallayout.partition.selection_schedule import BASE, EXTRA, schedule

DROP = {"0": [], "1": ["fixed"], "2": ["discount", "fixed"]}


@pytest.mark.parametrize("triggered", [True, False])
@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("local", [0, 1, 2])
def test_every_arm_spends_same_budget(triggered, supported, local):
    for name, (how, _, _) in policy.ARMS.items():
        pool, c = policy.plan(how, triggered, supported, local, DROP)
        assert len(set(pool)) + c == (10 if triggered else 3)
        assert pool[0] == "base"
        if how == "whole" or (how == "route" and not supported):
            assert c == 0 and pool[-2:] == EXTRA
        else:
            assert c == local
        if triggered and how in ("reserve", "route"):
            assert pool[-2:] == EXTRA
            assert set(BASE) - set(pool) == set(DROP[str(c)])


def test_never_remove_base_or_refund_failed_attempts():
    with pytest.raises(ValueError):
        policy.plan("reserve", True, True, 2, {"2": ["base", "discount"]})
    names, c = policy.plan("prior", False, True, 1, DROP)
    assert c == 1 and names == ("base", "extra0")
    names, c = policy.plan("reserve", False, True, 2, DROP)
    assert c == 2 and names == ("base",)


def test_schedule_uses_home_means_and_only_costs():
    # Repeated rooms in a large home must not overwhelm two independent homes.
    rows = []
    for h, key, n in [("a", "fixed", 20), ("b", "discount", 1), ("c", "discount", 1)]:
        for j in range(n):
            values = dict.fromkeys(BASE, 1.)
            values[key] = 0.
            rows.append(dict(uid=f"{h}/{j}", costs=values))
    out = schedule(rows)
    assert out["triggered"] == 22 and out["homes"] == 3
    assert out["tables"]["1"][0]["increase"] == pytest.approx(2/3)
    assert out["tables"]["1"][1]["increase"] == pytest.approx(1/3)
    assert len(out["tables"]["2"]) == 21


def fake_cut():
    sample = dict(centers=np.array([[-1., 0.], [1., 0.]]),
                  rays=np.array([[[1., 0.], [0., 1.], [1., 0.]],
                                 [[-1., 0.], [0., 1.], [-1., 0.]]]),
                  near=np.ones((2, 3)), far=np.full((2, 3), 3.),
                  opening_mask=np.ones((2, 3), dtype=bool))
    pred = dict(membership=[0, 1], endpoints=[[0., -.5], [0., .5]], pixels=[1, 1])
    return sample, pred


def test_crossing_must_be_bilateral_and_wraps_panorama():
    obs, pred = fake_cut()
    cross, counts = policy.passage_mask(obs, obs["far"], pred)
    assert counts == [2, 2] and not cross[:, 1].any()
    pred["endpoints"].reverse()
    assert np.array_equal(policy.passage_mask(obs, obs["far"], pred)[0], cross)
    obs["far"][1, 0] = 1.10
    mask, counts = policy.passage_mask(obs, obs["far"], pred)
    assert counts == [2, 0] and not mask.any()
    pred["endpoints"] = [[0., .1], [0., .2]]
    assert policy.passage_mask(obs, obs["far"], pred)[1] == [0, 0]


def test_passage_penalty_uses_only_the_selected_directions():
    obs, pred = fake_cut()
    mask, _ = policy.passage_mask(obs, obs["far"], pred)
    assert policy.passage_loss(box(-2., -.1, 2., .1), obs, obs["far"], mask) == 0
    assert policy.passage_loss(box(-1.5, -.1, 1.5, .1), obs, obs["far"], mask) == pytest.approx(.4)


def test_reject_disconnected_and_score_the_entire_available_pool():
    pool = dict(base=dict(cost=.2, components=1, passage=.9),
                fixed=dict(cost=.3, components=1, passage=.0),
                split=dict(cost=.1, components=2, passage=.0))
    def winner(connect, penalty):
        return policy.decide(pool, ("base", "fixed"), 2, connect, penalty)["choice"]
    assert winner(False, False) == "split"
    assert winner(True, False) == "base"
    assert winner(True, True) == "fixed"
    pool["fixed"]["cost"] = .2
    assert winner(True, False) == "base"


def test_oracle_accounting_includes_vetoed_arms_without_changing_decisions():
    pool = {k: dict(wkt=box(0, 0, x, 1).wkt, cost=.1)
            for k, x in (("base", .4), ("split", .7), ("extra0", 1.))}
    row = dict(uid="test", group="dev", seed=123, view_ids=[1, 2],
               budget=3, direct_calls=3, pool=pool, split_reason=None,
               physical_calls=5, direct_seconds=.1, crossing=[1, 1],
               arms={"test": dict(eligible=["base", "split"], choice="base", calls=3, local_calls=2)})
    arm = score_row(row, box(0, 0, 1, 1))["arms"]["test"]
    assert arm["iou"] == pytest.approx(.4)
    assert arm["pool_loss"] == pytest.approx(.3)
    assert arm["rank_loss"] == pytest.approx(.3)
