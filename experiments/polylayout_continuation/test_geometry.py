import json

import numpy as np
import pytest
from shapely.geometry import Polygon

from experiments.polylayout_four_view import radial
from .geometry import _first_returns, _observations, fit_iou, score, solve


def _room():
    ring = np.array([[-2., -2], [3, -2], [3, 0], [0, 0], [0, 2], [-2, 2]])
    centers = np.array([[-1., -1], [-1., 1], [1., -1], [2., -1]])
    angle = np.arange(256) * 2*np.pi/256 + .013
    rays = np.column_stack((np.cos(angle), np.sin(angle)))
    segments = list(zip(ring, np.roll(ring, -1, axis=0)))
    depth = np.array([np.min([radial._segment_hits(c, rays, np.asarray(seg))
                             for seg in segments], axis=0) for c in centers])
    rotation = radial._basis(.29)
    polygon = ring @ rotation.T
    return dict(centers=centers @ rotation.T, rays=np.tile(rays @ rotation.T, (4, 1, 1)),
                near=depth.copy(), far=depth, prob=np.zeros_like(depth),
                opening_mask=np.zeros_like(depth, dtype=bool), ceiling=np.full(4, 2.6),
                polygon=polygon, height_m=2.6,
                regions_json=np.array(json.dumps({"part": polygon.tolist()})))


def test_hit_distance_and_active_wall_jacobian():
    s = _room()
    normals = np.array([1, 0, 1, 0, 1, 0])
    params = np.array([.29, -2., 3., 0., 0., 2., -2.])
    centers, rays = np.repeat(s["centers"], 256, axis=0), s["rays"].reshape(-1, 2)
    distance, jacobian = _first_returns(params, normals, centers, rays, 12.)
    np.testing.assert_allclose(distance, s["near"].ravel())
    for k in range(len(params)):
        increment = np.zeros_like(params)
        increment[k] = 1e-7
        upper = _first_returns(params + increment, normals, centers, rays, 12.)[0]
        lower = _first_returns(params - increment, normals, centers, rays, 12.)[0]
        np.testing.assert_allclose((upper-lower)/2e-7, jacobian[:, k], atol=1e-6)


def test_learned_fit_uses_observations_only_and_reports_missing_geometry():
    sample = _room()
    depth = sample["far"]
    low = np.zeros_like(depth)
    pred = solve(sample, "T4", depth, low)
    assert pred["status"] == "ok", pred
    assert pred["diagnostics"]["free_space"]
    assert pred["diagnostics"]["fitted_rays"] == 384
    measured = score(pred, sample)
    assert measured["iou2d"] > .97
    assert measured["iou3d"] == pytest.approx(measured["iou2d"])
    assert measured["boundary_f1"] == pytest.approx(1.)
    assert measured["weak_wall_length_m"] > 0
    assert measured["weak_wall_recall"] == pytest.approx(1.)
    assert measured["worst_region_coverage"] == pytest.approx(1. - measured["missing_area_ratio"])
    assert fit_iou(sample, "T4", depth, low) == pytest.approx(measured["iou2d"])
    public = {k: sample[k] for k in ("centers", "rays", "near", "far", "prob")}
    other = solve(public, "shift", depth, np.full_like(depth, .1))
    np.testing.assert_allclose(other["polygon"], pred["polygon"])
    assert score(other, sample)["iou3d"] is None
    bad = solve(sample, "T4", depth, low + np.nan)
    assert score(bad, sample)["iou2d"] is None
    assert np.isnan(fit_iou(sample, "T1", depth[:, :-1], low))


def test_union_uses_raw_extended_predictions_and_b4_keeps_frozen_rules():
    sample = _room()
    sample["near"] *= .55
    sample["opening_mask"][:, :35] = True
    b1 = solve(sample, "B1")
    assert score(b1, sample)["iou2d"] > .98
    assert fit_iou(sample, "B2") < fit_iou(sample, "B3") - .1
    expected = radial.estimate(_observations(sample))
    pred = solve(sample, "B4")
    assert pred["diagnostics"]["withheld_whole_rays"] > 0
    np.testing.assert_allclose(pred["polygon"], expected["polygon"])
    assert Polygon(pred["polygon"]).is_valid


def test_fully_visible_walls_have_undefined_weak_recall():
    square = [[-3., -3.], [3., -3.], [3., 3.], [-3., 3.]]
    sample = dict(polygon=square, centers=_room()["centers"])
    metrics = score({"polygon": square}, sample)
    assert metrics["weak_wall_length_m"] == 0.
    assert metrics["weak_wall_recall"] is None
    assert metrics["boundary_f1"] == pytest.approx(1.)
    assert metrics["missing_area_ratio"] == 0.


def test_downweighting_a_corrupted_station_changes_joint_geometry():
    sample = _room()
    depth = sample["near"].copy()
    depth[0] *= 1.3
    weight = np.ones_like(depth)
    uniform = fit_iou(sample, "T4", depth, weight)
    weight[0] = 0.
    robust = fit_iou(sample, "T4", depth, weight)
    assert robust > uniform + .01
    assert fit_iou(sample, "shift", depth, weight) == pytest.approx(robust)
    assert abs(fit_iou(sample, "T3", depth, weight) - robust) > 1e-5


def test_topology_review_uses_all_rays_and_no_reference_polygon():
    from .topology import reconsider
    sample = _room()
    square = np.array([[-2., -2.], [3., -2.], [3., 2.], [-2., 2.]]) @ radial._basis(.29).T
    bad = dict(status="ok", polygon=square.tolist(), diagnostics={}, seconds=0.)
    obs = {k: sample[k] for k in ("centers", "rays", "near", "far", "prob")}
    good = reconsider(obs, "T3", obs["near"], np.ones_like(obs["near"]), bad)
    info = good["diagnostics"]["review"]
    assert info["stride_offset"] is not None
    assert info["discrepancy_m"] < info["original_discrepancy_m"] - .02
    assert score(good, sample)["iou2d"] > .95
    assert reconsider(obs, "T3", obs["near"], np.ones_like(obs["near"]), good) is good
