"""Synthetic checks that rescoring stays inside the original solver budget."""
from copy import deepcopy

import numpy as np
import pytest
from shapely.geometry import box

from portallayout.partition import budget_ranker as ranker, budget_selection as selection
from tools.run_budget_ranker import rank_one


def room():
    pool = {name: dict(cost=cost, passage=.01, components=1, wkt=box(0, 0, x, 2).wkt)
            for name, cost, x in (("base", .3, 2), ("extra0", .2, 3),
                                  ("extra1", .1, 4), ("split", .05, 5))}
    matched = selection.decide(pool, ["base", "extra0", "extra1"], 0, False, False)
    hybrid = selection.decide(pool, ["base"], 2, True, True)
    return dict(pool=pool, arms=dict(hybrid=hybrid, matched=matched),
                uid="synthetic", group="dev", view_ids=["A", "B", "C", "D"],
                budget=3, direct_calls=3, seed=123)


def synthetic_model():
    keys, x = ranker.pool_features(room(), "hybrid")
    assert keys == ["base", "split"]
    return ranker.fit([(x, [.9, .5])])


def test_pool_centring_relative_target_and_control_budget():
    r = room()
    keys, x = ranker.pool_features(r, "hybrid")
    assert np.allclose(x.mean(0), 0.)
    model = synthetic_model()
    shifted = ranker.fit([(x, [.7, .3])])
    assert np.allclose(model["beta"], shifted["beta"])
    result = rank_one(r, model)
    assert result["arms"]["hybrid"]["choice"] == "split"
    assert result["arms"]["hybrid_ranked"]["choice"] == "base"
    assert all(a["calls"] == 3 for a in result["arms"].values())
    assert result["new_calls"] == 0


def test_hidden_candidate_and_metadata_cannot_change_choice():
    model = synthetic_model()
    r = room()
    first = ranker.choose(r, "hybrid", model)
    r["pool"]["extra1"].update(wkt="DO NOT READ", cost=-10)
    r.update(uid="different", group="other", seed=1, truth=True)
    assert ranker.choose(r, "hybrid", model) == first


def test_disconnected_and_missing_candidates_stay_excluded():
    r = room()
    r["pool"]["split"].update(components=2, wkt="DO NOT READ")
    r["arms"]["hybrid"]["choice"] = "base"
    assert ranker.choose(r, "hybrid", synthetic_model())["scores"] == {"base": 0.}
    r["pool"]["base"]["cost"] = None
    r["arms"]["hybrid"]["choice"] = None
    assert ranker.choose(r, "hybrid", synthetic_model())["choice"] is None


def test_overbudget_or_mismatched_control_fails():
    r = room()
    bad = deepcopy(r)
    bad["arms"]["hybrid"]["calls"] += 1
    with pytest.raises(ValueError):
        rank_one(bad, synthetic_model())
    bad = deepcopy(r)
    bad["arms"]["hybrid"]["choice"] = "base"
    with pytest.raises(ValueError):
        rank_one(bad, synthetic_model())
