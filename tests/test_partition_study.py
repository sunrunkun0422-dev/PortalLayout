"""Protocol tests for the scientific comparisons, independent of local RGB data."""
import numpy as np
import pytest
import torch

from portallayout.partition import inference, metrics, training


def test_scores_keep_common_permutation_and_disallow_unknowns():
    mask = torch.eye(2).reshape(1, 2, 1, 2)
    batch = dict(region=mask, membership=torch.tensor([[0, 0, 1, 1]]),
                 endpoints=torch.tensor([[[0., 1.], [1., 0.]]]),
                 valid=torch.ones(1, 4, dtype=torch.bool), supervised=torch.tensor([True]))
    output = dict(region=(mask.flip(1) - .5) * 12, endpoints=batch["endpoints"].flip(1),
                  camera=torch.eye(2)[1 - batch["membership"]])
    result = metrics.scores(output, batch)
    assert result["joint"] == 1 and result["miou"] == 1 and result["endpoint_m"] == 0
    output["camera"] = output["camera"].flip(2)
    result = metrics.scores(output, batch)
    assert result["exact"] == 0 and result["camera_only"] == 1 and result["joint"] == 0
    batch["supervised"][0] = False
    with pytest.raises(ValueError):
        metrics.scores(output, batch)


def test_no_drop_of_unbalanced_and_abstaining_cases():
    batch = dict(region=torch.eye(2).reshape(1, 2, 1, 2), membership=torch.tensor([[0, 0, 0, 1]]),
                 endpoints=torch.zeros(1, 2, 2), valid=torch.ones(1, 4, dtype=torch.bool),
                 supervised=torch.tensor([True]))
    output = dict(region=batch["region"] * 2 - 1, endpoints=batch["endpoints"],
                  camera=torch.eye(2)[batch["membership"]])
    r = metrics.scores(output, batch)
    assert r["balanced"] == 0 and r["exact"] == 1 and r["joint"] == 0
    gate = dict(model={"status": "insufficient_training"},
                calibration={"status": "calibration_infeasible", "threshold": None})
    action, stats = inference.decide(object(), {"reason": None}, None, gate)
    assert action is None and stats["reason"] == "calibration_infeasible"


def test_crossfit_includes_auxiliary_household_siblings():
    m = dict(source_train=["%04d/main" % h for h in range(25)],
             aux_train=["%04d/aux" % h for h in range(30)],
             selection=["7777/val"], target_train=["8888/weak"])
    folds = training.folds(m)
    holdout = set()
    for i in range(5):
        train, weak, val = training.lists(m, "joint", i)
        houses = {u.split("/")[0] for u in train}
        missing = {h for h, j in folds.items() if j == i}
        assert not missing & houses and not holdout & missing
        assert not weak and val == m["selection"]
        holdout.update(missing)
    assert holdout == set(folds)


def test_budget_control_and_weak_coverage(monkeypatch):
    monkeypatch.setattr(training.data, "collate", lambda rows: rows)
    source = ["s%d" % i for i in range(434)]
    target = ["w%d" % i for i in range(183)]
    direct = list(training._batches(source, [], 7, 123, True))
    weak = list(training._batches(source, target, 7, 123, True))
    assert len(direct) == len(weak) == 23
    assert [len(b) for b in direct] == [len(b) for b in weak]
    assert [b[::2] for b in direct] == [b[::2] for b in weak]
    assert set(sum(weak, [])[1::2]) == set(target)
    assert not set(sum(direct, [])) & set(target)


def test_prediction_allowlist_and_wrong_azimuth_control():
    batch = {k: torch.zeros((1, 2, 256)) for k in training.PUBLIC}
    batch["opening"][0, 0, 5] = 1.
    batch.update(region="hidden", membership="hidden", union="hidden", endpoints="hidden")
    observed = inference.predict(lambda x: x, batch, True)
    assert set(observed) == set(training.PUBLIC)
    assert observed["opening"][0, 0, 69] == batch["opening"][0, 0, 5] == 1.
    assert torch.equal(observed["depth"], batch["depth"])
    assert not torch.equal(batch["opening"], observed["opening"])


def test_masks_and_assignments_are_exported_without_padding():
    batch = dict(view_ids=[["a", "b"]], origin=torch.tensor([[-1., 2.]]), span=torch.tensor([5.]))
    output = dict(camera=torch.eye(2)[torch.tensor([[1, 0, 0]])],
                  region=torch.tensor([[[[.5, -.1, -.2]], [[-.5, -.1, .3]]]]),
                  endpoints=torch.zeros(1, 2, 2), confidence=torch.tensor([.7]), feasible=torch.tensor([0.]))
    p, mask = next(inference.decode(output, batch))
    assert p["membership"] == [1, 0] and p["pixels"] == [1, 1]
    assert np.array_equal(mask, [[1, 0, 2]])


def test_mask_agreement_is_distinct_from_local_polygon_overlap(tmp_path):
    from tools.diagnose_partition_validation import spatial_agreement
    path = tmp_path / "mask.npz"
    mask = np.ones((256, 256), dtype=np.uint8)
    mask[:, 128:] = 2
    np.savez_compressed(path, mask=mask, origin=[0., 0.], span=2.)
    west = [[0., 0.], [1., 0.], [1., 2.], [0., 2.]]
    east = [[1., 0.], [2., 0.], [2., 2.], [1., 2.]]
    whole = [[0., 0.], [2., 0.], [2., 2.], [0., 2.]]
    good = spatial_agreement([west, east], path)
    assert good["mask_iou"] == [1., 1.] and good["fraction"] == 0.
    same = spatial_agreement([whole, whole], path)
    assert same["mask_iou"] == [.5, .5] and same["fraction"] == 1.
