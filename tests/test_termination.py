import numpy as np
import pytest

from portallayout.continuation import termination as t


def wall():
    centers = np.array([[0., 0.], [1., -1.], [1., 1.]])
    az = np.arange(256) * 2 * np.pi / 256
    rays = np.tile(np.stack((np.cos(az), np.sin(az)), axis=-1), (3, 1, 1))
    planes = (4 - centers[:, 0:1]) / np.maximum(rays[:, :, 0], 0.25)
    near, far, depth = planes.copy(), planes.copy(), planes.copy()
    near[0] = 2.
    far[0] = 7.
    depth[0] = 6.
    return dict(centers=centers, near=near, far=far, depth=depth, rays=rays)


def test_two_views_generate_a_third_range_without_labels():
    obs = wall()
    estimates = t.hypotheses(obs)
    assert estimates[0, 0] == pytest.approx(4.)
    assert not np.isfinite(estimates[1:]).any()
    # No reference geometry can steer the prediction.
    np.testing.assert_allclose(t.hypotheses(dict(obs, gt=0, polygon=0)), estimates)


def test_one_support_view_cannot_validate_itself():
    obs = wall()
    cropped = {k: v[:2] for k, v in obs.items()}
    assert not np.isfinite(t.hypotheses(cropped)).any()


def test_free_space_rejects_spurious_hit():
    obs = wall()
    extra = {k: np.concatenate([v, v[1:2]], axis=0) for k, v in obs.items()}
    extra["centers"][-1, 1] = -2
    for key in ("near", "far", "depth"):
        extra[key][-1] = 12.
    assert not np.isfinite(t.hypotheses(extra)[0, 0])


def test_opening_ablation_keeps_the_seam_and_drops_isolated_hits():
    third = np.array([[3., np.nan, 1., np.nan, 3., 3., np.nan, 3.]])
    p = np.array([[1., 1., 1., 0., 0., 0., 0., 1.]])
    assert np.flatnonzero(t.adoption(third, p, "open")).tolist() == [0, 7]
    assert np.flatnonzero(t.adoption(third, p, "nogate")).tolist() == [0, 4, 5, 7]
    assert not t.adoption(third, p, "shift").any()
    with pytest.raises(ValueError):
        t.adoption(third, p, "bad")


def test_nearest_finite_hit_and_parallel_rejection():
    got = t._intersections(np.zeros(2), np.eye(2), np.array([[2, -1], [1, -1]]),
                           np.array([[0, 2], [0, 2]]))
    np.testing.assert_array_equal(got, [1., np.inf])


def test_own_near_endpoint_cannot_be_relabelled_as_a_third_point():
    obs = wall()
    obs["near"][0, 0] = 3.9
    assert not np.isfinite(t.hypotheses(obs)[0, 0])


def test_variable_input_order_does_not_change_support_count():
    obs = wall()
    original = t.hypotheses(obs)
    order = [2, 0, 1]
    np.testing.assert_allclose(t.hypotheses({k: v[order] for k, v in obs.items()}),
                               original[order])


def test_equal_budget_control_when_there_is_no_alternative():
    # A four-metre square, all views agree on the full circumference.
    obs = wall()
    c = obs["centers"][:, None, :]
    rays = obs["rays"]
    with np.errstate(divide="ignore"):
        hit = np.where(rays >= 0., (2. - c) / rays, (-2. - c) / rays).min(axis=-1)
    obs.update(depth=hit, near=hit, far=hit, ceiling=np.array([3., 3., 3.]),
               prob=np.ones_like(hit), opening_mask=np.ones_like(hit, dtype=bool))
    methods, _, _ = t.predict(obs)
    for tag in ("matched", "matched_open", "matched_shift", "matched_nogate"):
        assert methods[tag][1]["solves"] == 3
        assert methods[tag][1]["changed_rays"] == 0
        assert methods[tag][0]["polygon"] == methods["matched"][0]["polygon"]
