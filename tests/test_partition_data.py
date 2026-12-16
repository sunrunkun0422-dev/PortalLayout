import numpy as np
import pytest
import torch

from portallayout.partition import data


def _room():
    return dict(
        partial_room_ids=["left", "right"],
        graph=dict(cuts=[dict(valid=True, edge_ids=[1], sides=[["right"], ["left"]])],
                   pairs=[[0, 1], [3, 2]],
                   side_openings=[{}, {}, {"xy": [[2.1, 1], [2.1, 2]]},
                                  {"xy": [[2., 1], [2., 2]]}]),
        room_polygon=[[0., 0], [4, 0], [4, 3], [0, 3]],
        # Region order intentionally differs from both the camera and cut orders.
        region_polygons={"left": [[0, 0], [2, 0], [2, 2], [3, 2], [3, 3], [0, 3]],
                         "right": [[2, 0], [4, 0], [4, 3], [3, 3], [3, 2], [2, 2]]},
        panos=dict(a={"region": "left"}, b={"region": "right"}, c={}))


def _save(root, uid, count):
    path = root / "all" / (uid + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    angle = 2 * np.pi * np.arange(256) / 256
    rays = np.tile(np.stack([np.cos(angle), np.sin(angle)], -1), (count, 1, 1))
    all_ones = np.ones((count, 256))
    np.savez(path, rays=rays, view_ids=np.array(["a", "b", "c"][:count]),
             centers=np.array([[1, 1], [3, 1], [1, 2]])[:count], near=all_ones,
             far=all_ones * 2, prob=all_ones / 4, depth=all_ones,
             depth_3407=all_ones * 3, features=np.zeros((count, 256, 128), np.float16),
             membership=np.ones(count), gt=np.full_like(all_ones, np.nan))


def test_finite_segment_and_consistent_mask_permutation():
    out = data.targets(_room(), ["a", "b", "c"], np.zeros(2), 4.)
    assert out["membership"].tolist() == [1, 0, -1]
    assert out["endpoints"].tolist() == [[2., 1.], [2., 2.]]
    assert out["region"][:, 64, 160].tolist() == [1, 0]
    assert out["region"][:, 160, 160].tolist() == [0, 1]  # across extended line
    assert not out["region"][:, 224].any()
    np.testing.assert_array_equal(out["region"].sum(0), out["union"])
    assert out["union"].mean() == .75


def test_weak_only_needs_the_outer_silhouette():
    weak = data.targets(dict(room_polygon=_room()["room_polygon"]), ["unknown"], np.zeros(2),
                        4., supervised=False)
    assert not weak["supervised"] and weak["union"].sum() > 0
    assert not weak["region"].any() and not weak["endpoints"].any()
    assert weak["membership"].tolist() == [-1]


def test_prediction_does_not_access_room_or_read_labels(tmp_path, monkeypatch):
    _save(tmp_path, "synthetic", 2)
    monkeypatch.setattr(data, "rooms", lambda *_: pytest.fail("Prediction looked up labels"))
    item = data.PartitionDataset(tmp_path, ["synthetic"], None, seed=3407)[0]
    assert item["membership"].tolist() == [-1, -1] and "gt" not in item
    assert not item["supervised"] and not item["union"].any()
    assert (item["depth"] == 3).all()
    np.testing.assert_allclose(item["span"], 8 * 1.2)
    np.testing.assert_allclose(item["origin"], [2 - 4.8, 1 - 4.8])
    with pytest.raises(KeyError):
        data.PartitionDataset(tmp_path, ["synthetic"], None, seed=2026)[0]


def test_padding_mixed_supervision_and_frame_independence(tmp_path, monkeypatch):
    _save(tmp_path, "s", 3)
    _save(tmp_path, "w", 2)
    monkeypatch.setattr(data, "rooms", lambda uids: {uid: _room() for uid in uids})
    source = data.PartitionDataset(tmp_path, ["s"], True)[0]
    pred = data.PartitionDataset(tmp_path, ["s"], None)[0]
    for field in ("centers", "origin", "span", "features", "depth", "valid"):
        np.testing.assert_array_equal(pred[field], source[field])
    weak = data.PartitionDataset(tmp_path, ["w"], False)[0]
    batch = data.collate([source, weak])
    assert batch["supervised"].tolist() == [True, False]
    assert batch["valid"].tolist() == [[True, True, True], [True, True, False]]
    assert batch["membership"].tolist() == [[1, 0, -1], [-1, -1, -1]]
    assert batch["features"].shape == (2, 3, 256, 128)
    assert batch["features"].dtype == torch.float16
    assert batch["membership"].dtype == torch.long
    assert batch["valid"].dtype == batch["supervised"].dtype == torch.bool
    assert batch["span"].dtype == batch["origin"].dtype == torch.float32
    assert batch["region"].shape == (2, 2, 256, 256)
    assert not batch["rays"][1, 2].any()


def test_frozen_manifest_and_household_guard():
    required = (data.dataset.MANIFEST / "all_rooms.jsonl", data.dataset.MANIFEST / "room_index.jsonl")
    from portallayout.continuation.inputs import old

    if not all(p.is_file() for p in (*required, old.ROOT / "manifest.json")):
        pytest.skip("Requires the local indexed ZInD and frozen continuation manifests")
    manifest = data.build_manifest()
    assert len(set(manifest["source_test"]) & set(manifest["simple_test"])) == 4
    assert set(manifest["complex_test"]) == set(manifest["target_test"] + manifest["hidden_test"])
    assert len(set(manifest["source_train"] + manifest["aux_train"])) == 434
    # Keep counts fixed but put one selection house into calibration.
    other = manifest["calibration"]
    homes = [uid.split("/")[0] for uid in other]
    index = next(i for i, house in enumerate(homes) if homes.count(house) == 1)
    other[index] = manifest["selection"][0]
    with pytest.raises(ValueError, match="leakage"):
        data._check_manifest(manifest)
