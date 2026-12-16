import json

import numpy as np
import pytest
from shapely.geometry import Polygon

from experiments.polylayout_continuation.test_geometry import _room
from portallayout.partition import reconstruction as backend


def observation():
    obs = _room()
    obs["depth"] = obs["far"].copy()
    return obs


def test_adaptive_parity_seed_guard_and_extra_two_unsplit_solves(monkeypatch):
    s = observation()
    s["depth_123"], s["depth_3407"] = s["near"] * .8, s["far"]
    sample = backend.observation(s, 3407)
    assert set(sample) == set(backend.old.OBSERVATIONS) | {"depth", "depth_seed"}
    np.testing.assert_array_equal(sample["depth"], s["far"])
    with pytest.raises(ValueError):
        backend.whole(sample, 123)
    with pytest.raises(ValueError):
        backend.observation(s, 2026)
    ref, _, _, _ = backend.verify.variants(s, s["far"])
    solve = backend.verify.geometry.solve
    widths = []

    def track(obs, *args):
        widths.append(obs["near"].shape[1])
        assert "polygon" not in obs
        return solve(obs, *args)

    monkeypatch.setattr(backend.verify.geometry, "solve", track)
    baseline, matched = backend.whole_pair(sample, 3407)
    assert widths == [256, 64, 64]
    assert baseline.equals(Polygon(ref["adaptive"]["polygon"]))
    assert matched.is_valid


def test_distance_groups_and_rejections():
    s = observation()
    labels = backend.distance_groups(s)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    centers = np.array([[1., 1.], [8., 1.], [1., 1.5], [8., 2.], [1., .5]])
    np.testing.assert_array_equal(backend.distance_groups({"centers": centers}), [0, 1, 0, 1, 0])
    for groups, endpoints, reason in [
        ([0, 0, 0, 1], None, "insufficient_distinct_centers"),
        ([0, 0, 1, -1], None, "invalid_membership"),
        (labels, np.zeros((2, 2)), "degenerate_segment"),
        (labels, [[np.nan, 0], [1, 1]], "invalid_endpoints"),
        (labels, [[80, 80], [90, 80]], "unobserved_segment"),
    ]:
        p, info = backend.split(s, 123, groups, endpoints)
        assert p is None and info["reason"] == reason and info["overlap"] is None
        json.dumps(info, allow_nan=False)
    s["centers"][0] = s["centers"][1]
    assert backend.split(s, 123, labels, None)[1]["reason"] == "insufficient_distinct_centers"


def test_finite_interface_and_joint_group_permutation():
    s = observation()
    segment = np.array([[0., -2.], [0., 0.]]) @ backend.verify.radial._basis(.29).T
    hits = backend.verify.radial._segment_hits(s["centers"][:, None], s["rays"], segment)
    s["opening_mask"] = s["depth"] > hits + .15
    s["near"] = np.minimum(s["depth"], hits)
    baseline = backend.whole(s, 123)
    labels = np.array([0, 0, 1, 1])
    geometries, features = [], []
    for member, edge in [(labels, segment), (1 - labels, segment[::-1])]:
        geom, info = backend.split(s, 123, member, edge)
        assert info["status"] == "ok" and info["through_rays"] > 0
        assert info["overlap"] < .1
        assert abs(geom.area - Polygon(s["polygon"]).area) < .1
        x = backend.gain_features(s, baseline, geom, info, member, [.9] * 4, .8)
        json.dumps([x, info], allow_nan=False)
        geometries.append(geom)
        features.append(x)
    assert geometries[0].symmetric_difference(geometries[1]).area < 1e-6
    np.testing.assert_allclose(*features, atol=1e-6)
    local = backend.public(s)
    # A ray hitting only the extension of the interface remains at full depth.
    local["near"] = np.full_like(local["near"], .2)
    local["opening_mask"] = np.ones_like(local["near"], bool)
    depth, _, _ = backend._local_depth(local, s["depth"], segment)
    np.testing.assert_array_equal(depth[~np.isfinite(hits)], s["depth"][~np.isfinite(hits)])


def test_refusion_inputs_are_strictly_group_local(monkeypatch):
    s = observation()
    seen = []

    def recompute(local, seed):
        assert set(local) == set(backend.old.OBSERVATIONS)
        seen.extend(local["centers"])
        assert len(local["centers"]) == 2 and seed == 123
        return local["near"]

    monkeypatch.setattr(backend, "_group_depth", recompute)
    result, info = backend.split(s, 123, [0, 1, 1, 0], None, refusion=True)
    assert result.is_valid and info["refusion"]
    np.testing.assert_array_equal(seen, s["centers"][[0, 3, 1, 2]])


def test_disconnected_local_fits_are_preserved(monkeypatch):
    s = observation()
    regions = [
        [[-2., -2.], [-.1, -2.], [-.1, 2.], [-2., 2.]],
        [[.1, -2.], [3., -2.], [3., 0.], [.1, 0.]],
    ]
    rings = [(np.array(x) @ backend.verify.radial._basis(.29).T).tolist() for x in regions]
    monkeypatch.setattr(backend.verify.geometry, "solve",
                        lambda *args: dict(status="ok", polygon=rings.pop(0)))
    geom, info = backend.split(s, 123, [0, 0, 1, 1], None)
    assert info["components"] == 2 and info["overlap"] == 0.
    assert geom.geom_type == "MultiPolygon"


def test_gain_fit_missing_rows_household_weights_and_calibration():
    assert backend.predict_gain(backend.fit_gain([], []), [1.]) is None
    assert backend.calibrate_gain([], [], [])["threshold"] is None
    model = backend.fit_gain([[0], [0], [1], [2], None], [-.1, -.1, .1, .3, None],
                             ["a", "a", "b", "c", "d"])
    assert model["offset"] == pytest.approx(.1)
    assert model["n"] == 4 and model["houses"] == 3
    assert backend.predict_gain(model, [2]) > backend.predict_gain(model, [1])
    assert backend.predict_gain(model, None) is None
    for homes, gain in [(["a", "a", "b"], [.1] * 3),
                        (["a", "b", "c"], [.8, -.1, -.1]),
                        (["a", "b", "c"], [.8, None, .1])]:
        cal = backend.calibrate_gain([.12] * 3, gain, homes)
        assert cal["status"] == "calibration_infeasible"
        assert not backend.should_split(cal, .9)
    cal = backend.calibrate_gain([.05, .05, .05, .004, None],
                                 [.1, .1, .1, -.3, None], list("abcde"))
    assert cal["threshold"] == .005
    assert backend.should_split(cal, .05) and not backend.should_split(cal, .005)
    json.dumps([model, cal], allow_nan=False)


def test_legacy_multipolygon_initialization_is_a_local_failure(monkeypatch):
    def failure(*args):
        raise AttributeError("'MultiPolygon' object has no attribute 'exterior'")

    monkeypatch.setattr(backend.verify.geometry, "solve", failure)
    geom, stats = backend.split(observation(), 123, [0, 0, 1, 1], None)
    assert geom is None and stats["reason"] == "local_fit_failed"
    assert stats["detail"] == "unsupported_multipolygon_initialization"
    with pytest.raises(AttributeError):
        backend._geometry_call(lambda: getattr(object(), "missing"))
