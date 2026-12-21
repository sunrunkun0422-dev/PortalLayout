"""Synthetic tests for joint ranking under a per-room geometry-fit budget."""
import sys

import numpy as np
import pytest
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon, box

from portallayout.continuation import verify
from portallayout.continuation.reprojection import first_hits
from portallayout.partition import reconstruction as backend, unified


def sample_room():
    centers = np.array([[0., 0.], [.5, 0.]])
    theta = np.arange(256) * np.pi / 128
    rays = np.broadcast_to(np.stack((np.cos(theta), np.sin(theta)), axis=1), (2, 256, 2))
    obs = dict(centers=centers, rays=rays)
    p = box(-2., -2., 2., 2.)
    depth = first_hits(obs, list(p.exterior.coords)[:-1])
    obs.update(near=depth, far=depth, prob=np.zeros_like(depth),
               opening_mask=np.zeros_like(depth, bool), ceiling=np.full(2, 2.75))
    return obs, depth, p


@pytest.mark.parametrize("step", [None, 3])
def test_single_ring_matches_frozen_cost(step):
    obs, depth, _ = sample_room()
    p = box(-1.8, -2.1, 1.6, 1.3)
    mask = np.zeros_like(depth, bool)
    if step:
        mask[:, ::step] = True
    pred = dict(status="ok", polygon=list(p.exterior.coords)[:-1])
    assert unified.union_cost(p, obs, depth, mask) == pytest.approx(
        verify.cost(pred, obs, depth, mask), abs=1e-12)


def test_first_hit_includes_interior_rings_and_disconnected_parts():
    obs, _, p = sample_room()
    obs["rays"] = obs["rays"][:, :1]
    depth = np.array([[1.], [.5]])
    mask = np.zeros_like(depth, bool)
    hole = Polygon(p.exterior, [box(1., -.5, 1.8, .5).exterior])
    assert unified.union_cost(hole, obs, depth, mask) == pytest.approx(.004)
    assert unified.union_cost(p, obs, depth, mask) > .9
    assert unified.union_cost(box(-1., -1., .25, 1.), obs, depth, mask) is None
    parts = MultiPolygon([box(-1., -1., .25, 1.), box(.4, -1., 1., 1.)])
    assert unified.union_cost(parts, obs, np.array([[.25], [.5]]), mask) == pytest.approx(.004)


@pytest.mark.parametrize("base", [1, 8])
@pytest.mark.parametrize("local", [0, 1, 2])
def test_spent_calls_are_not_refunded(base, local):
    costs = dict(whole=.8, split=None, extra0=.6, extra1=.4, extra2=.3, extra3=.2)
    a = unified.choices(costs, base, local, False)
    assert a["gate"]["eligible"] == a["unified_no_fill"]["eligible"]
    assert a["gate"]["calls"] == a["unified_no_fill"]["calls"] == base + local
    assert a["matched"]["calls"] == a["unified"]["calls"] == base + 2
    assert a["matched4"]["calls"] == a["unified4"]["calls"] == base + 4
    assert a["unified"]["choice"] == ["extra1", "extra0", "whole"][local]
    assert a["unified4"]["choice"] == ["extra3", "extra2", "extra1"][local]


def test_tie_breaking_and_rejections():
    costs = dict(whole=.5, split=.5, extra0=.5, extra1=.4, extra2=None, extra3=.2)
    a = unified.choices(costs, 8, 2, True)
    assert a["gate"]["choice"] == "split"
    assert a["unified_no_fill"]["choice"] == "whole"
    assert a["unified"]["choice"] == "whole"
    assert a["unified4"]["choice"] == "extra1"
    costs["split"] = .3
    assert unified.choices(costs, 8, 2, False)["unified"]["choice"] == "split"
    for base, local in [(8, 1), (7, 2), (8, 3)]:
        with pytest.raises(ValueError):
            unified.choices(costs, base, local, False)


def test_failed_solve_counts_and_restores_profiler():
    previous = sys.getprofile()
    with pytest.raises(RuntimeError, match="Fit budget exceeded"):
        with unified.count_fits(1) as calls:
            assert verify.geometry.solve({}, "T2")["status"] == "radial_failed"
            assert calls == ["solve"]
            verify.geometry.solve({}, "T2")
    assert sys.getprofile() is previous


def test_full_prediction_without_partition_or_truth():
    sample, depth, _ = sample_room()
    obs = backend.observation(dict(sample, depth_123=depth), 123)
    gate = dict(model={"status": "not_fitted"},
                calibration={"status": "calibration_infeasible", "threshold": None})
    pred = dict(pixels=[0, 0], membership=[0, 0], confidence=.1, mask_confidence=.1)
    row = unified.predict(obs, 123, pred, gate)
    assert row["local_calls"] == 0 and row["local_reason"] == "empty_region"
    assert row["calls"] == 5 and row["arms"]["unified"]["calls"] == 3
    baseline, matched = backend.whole_pair(obs, 123)
    for key, expected in zip(("whole", "gate", "matched", "unified"),
                             (baseline, baseline, matched, matched)):
        assert wkt.loads(row["arms"][key]["wkt"]).equals_exact(expected, 1e-12)
    with pytest.raises(ValueError, match="Mismatched fusion seed"):
        unified.predict(obs, 3407, pred, gate)
