"""Regression tests for supervision, frozen split assignment and view caching."""
import numpy as np
import pytest

from . import data


def _scene():
    complete = [[0, 0], [5, 0], [5, 4], [0, 4]]
    left = [[0, 0], [2, 0], [2, 4], [0, 4]]
    opening = dict(region="left", xy=[[2, 1.5], [2, 2.5]], status="matched")
    room = dict(room_polygon=complete, panos={"v": dict(region="left", visible=complete)},
                region_polygons={"left": left}, graph=dict(side_openings=[opening]))
    center = np.asarray([[1., 2.]])
    rays = np.array([[[1., 0.], [-1., 0.], [0., 1.], [1., 1.]]])
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return room, center, rays


def test_complete_first_hit_only_through_matched_finite_segment():
    room, center, rays = _scene()
    truth = data._targets(room, ["v"], center, rays, True)
    assert np.allclose(truth["gt"][0], [4., 1., 2., np.sqrt(8.)])
    assert truth["valid"].all()
    # NE crosses the extended line outside the actual opening.
    assert truth["continuation"].tolist() == [[1, 0, 0, -1]]
    assert truth["weak"].all()
    room["graph"]["side_openings"][0]["status"] = "ambiguous"
    assert data._targets(room, ["v"], center, rays, True)["continuation"][0, 0] == -1


def test_internal_and_visible_occlusions_mask_depth_and_continuation():
    room, center, rays = _scene()
    room["internal"] = [[[3, 1], [4, 1], [4, 3], [3, 3]]]
    truth = data._targets(room, ["v"], center, rays, True)
    assert truth["gt"][0, 0] == 4.
    assert not truth["valid"][0, 0]
    assert truth["continuation"][0, 0] == -1
    del room["internal"]
    room["panos"]["v"]["visible"] = room["region_polygons"]["left"]
    truth = data._targets(room, ["v"], center, rays, True)
    assert truth["valid"].tolist() == [[False, True, True, False]]
    assert truth["continuation"][0, 0] == -1


def test_endpoint_band_masks_nearby_hits_on_both_sides_of_opening():
    room, center, rays = _scene()
    room["graph"]["side_openings"][0]["xy"][0] = [2., 1.96]
    truth = data._targets(room, ["v"], center, rays, True)
    assert truth["valid"][0, 0]
    assert truth["continuation"][0, 0] == -1
    room["graph"]["side_openings"][0]["xy"] = [[0., 2.04], [0., 2.7]]
    truth = data._targets(room, ["v"], center, rays, True)
    assert truth["continuation"][0, 1] == -1


def test_holdout_labels_are_unknown_even_with_opening_reference():
    room, center, rays = _scene()
    del room["graph"], room["region_polygons"]
    truth = data._targets(room, ["v"], center, rays, False)
    assert truth["valid"].all()
    assert np.all(truth["continuation"] == -1)
    outside = data._targets(room, ["v"], np.array([[-1., -1.]]), rays, False)
    assert not outside["valid"].any()
    assert not outside["weak"].any()


def test_house_holdout_and_complex_room_groups():
    case = dict(split="train", house="0420", subgroup=dict(complex=True),
                truth=dict(raw_opening_count=2, openings=[[[1, 0], [1, 1]]]))
    assert data._group(case, set()) == "train"
    assert data._group(case, {"0420"}) is None
    case["truth"]["openings"] = []
    assert data._group(case, set()) is None
    case["split"] = "test"
    assert data._group(case, set()) == "hidden_test"
    case["truth"]["raw_opening_count"] = 0
    assert data._group(case, set()) == "target_test"
    case["subgroup"]["complex"] = False
    assert data._group(case, set()) == "simple_test"


def test_cached_inputs_preserve_seam_and_reject_view_swap(tmp_path):
    views = [dict(center=[i, 1.], id=f"v{i}") for i in range(4)]
    observations = [dict(center=v["center"], rays=[[1., 0.]] * 256, enclosed=[1.] * 256,
                         extended=[2.] * 256, opening_probability=[.3] * 256,
                         raw_intervals=[[255, 1]], ceiling_m=None) for v in views]
    sample = data._inputs(views, observations)
    assert np.flatnonzero(sample["opening_mask"][0]).tolist() == [0, 1, 255]
    assert np.isnan(sample["ceiling"]).all()
    uid = "0000/floor_01/complete_room_01"
    data._atomic_npz(tmp_path / "rooms" / (uid + ".npz"), sample)
    assert data.load(tmp_path, uid)["view_ids"].tolist() == ["v0", "v1", "v2", "v3"]
    with pytest.raises(ValueError, match="stations"):
        data._inputs(views, observations[::-1])
