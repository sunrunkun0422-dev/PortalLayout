"""Synthetic full-floor regressions. No benchmark download or GPU is required."""
import numpy as np
import pytest
import torch

from portallayout.continuation import round2_full as full


def test_manifest_draw_filter_and_ordered_checksum(tmp_path, monkeypatch):
    bc = full.bc
    monkeypatch.setattr(bc, "DEFAULT_ROOT", tmp_path)
    case = bc.make_case("zind", "0528/floor_01", {"room": [{"id": 1}, {"id": 2}]}, 0)
    key = bc.case_key(case)
    draws = [f"zind/0528/floor_01/two_{i}" for i in range(1, 6)]
    areas = ["stanford/area_1/all", "stanford/area_1/two_1"]
    cases = {k: bc.signature(case) for k in [key, *draws, "zind/0792/floor_01/two_1", *areas]}
    bc.save(tmp_path / "manifest.json", dict(strict=[case["group"]], cases=cases))
    path = tmp_path / "inputs" / (key + ".json")
    bc.save(path, case)
    assert full.benchmark_keys() == [key, *draws, areas[0]]
    assert full.load_case(key) == case
    case["rooms"]["room"].reverse()
    bc.save(path, case)
    with pytest.raises(ValueError, match="Changed benchmark input"):
        full.load_case(key)


def test_single_star_is_reused_and_unobserved_rooms_stay_absent(tmp_path, monkeypatch):
    bc = full.bc
    monkeypatch.setattr(bc, "DEFAULT_ROOT", tmp_path)
    case = bc.make_case("zind", "a/b", {"one": [{"id": 1}], "none": []}, 0)
    contract = {"device": "cuda"}
    bc.save(tmp_path / "portal_contract.json", contract)
    monkeypatch.setattr(full.bp, "_contract", lambda device: (dict(height_m=1.4), "sig"))
    saved = dict(status="ok", xy=[[0, 0], [0, 1], [1, 0]], floor_m=0, height_m=2.8)
    predictions = {"123": {"C": {"one": saved}}}
    path = full.benchmark_runner.checkpoint(tmp_path, case, "portal")
    row = dict(contract=bc.signature(contract), case=bc.signature(case),
               predictions=predictions, checksum=bc.signature(predictions))
    bc.save(path, row)
    assert full.prepare_case(case, tmp_path, {}, "cpu") == ({}, {"one": saved})
    saved["height_m"] = 4.
    bc.save(path, row)
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        full.prepare_case(case, tmp_path, {}, "cpu")


def test_windows_ties_and_nearest_neighbors():
    centers = np.column_stack(([0, 0, 0, 0, 0, 2, 1], np.zeros(7)))
    assert full._windows(centers[:4]) == {(0, 1, 2, 3): [0, 1, 2, 3]}
    windows = full._windows(centers)
    assert windows[(0, 1, 2, 3)] == [0, 1, 2, 3]
    assert windows[(0, 1, 2, 4)] == [4]
    assert windows[(0, 1, 5, 6)] == [5]
    assert windows[(0, 1, 2, 6)] == [6]


@pytest.mark.parametrize("n,mirror", [(2, False), (4, True), (5, True), (45, False)])
def test_every_rgb_encoded_once_and_each_anchor_returned_in_camera_order(monkeypatch, n, mirror):
    encoded = []

    class Backbone(torch.nn.Module):
        def forward(self, x, return_feature_pyramid):
            assert return_feature_pyramid and len(x) <= 4
            level = (x * 255).round()
            encoded.extend(level[:, 0, 0, 0].int().tolist())
            return {"feature_2d_pyramid": [None, level]}

    def correlate(pyramid, centers, rays, mode, rotations, channels):
        assert mode == "wide" and channels == 64 and len(centers) == min(n, 4)
        torch.testing.assert_close(pyramid[:, 0, 0, 0], centers[:, 0])
        assert (rotations is not None) == mirror
        return centers[:, :1], centers[:, 2:]

    def predict_batch(models, samples, views, device):
        s, = samples
        ids = s["centers"][:, :1]
        np.testing.assert_array_equal(ids, s["visual"])
        np.testing.assert_array_equal(ids + 2, s["corr"])
        assert views == min(n, 4)
        return [{m: dict(mass=ids[:, :, None], support=ids[:, :, None] + 1, depth=ids)
                 for m in models}]

    monkeypatch.setattr(full.wf.frontend, "_models", lambda device: (Backbone(),))
    monkeypatch.setattr(full.wf, "correlate", correlate)
    monkeypatch.setattr(full.wp, "predict_batch", predict_batch)
    ids = np.random.default_rng(7).permutation(n)
    obs = dict(centers=np.column_stack((ids, np.zeros(n))), rays=np.zeros((n, 256, 2)))
    rgb = [np.full((4, 8, 3), i, dtype=np.uint8) for i in ids]
    records = [dict(center_xyz_m=[i, 0, i + 2], camera_rt_matrix=np.eye(4))
               if mirror else dict(camera_height_m=i + 2) for i in ids]
    post = full._predict(obs, rgb, records, {"Z3": None, "Z5": None}, "cpu")
    assert encoded == ids.tolist()
    assert set(post) == {"Z3", "Z5"}
    for pred in post.values():
        np.testing.assert_array_equal(pred["depth"][:, 0], ids)
        np.testing.assert_array_equal(pred["mass"][:, 0, 0], ids)
        np.testing.assert_array_equal(pred["support"][:, 0, 0], ids + 1)
