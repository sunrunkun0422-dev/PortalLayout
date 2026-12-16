"""Protocol invariants: source-only learning, paired support and resumable runs."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pytest
import torch

from .common import INPUTS, manifest, model_inputs, to_tensors
from .evaluate import perturb
from .model import ContinuationModel
from .report import paired_delta, room_average
from .train import augment, supervision, train_one


def room():
    angles = np.arange(32) * (2 * np.pi / 32)
    rays = np.broadcast_to(np.stack([np.cos(angles), np.sin(angles)], -1), (4, 32, 2)).copy()
    stations = np.array([[.1, .1], [.1, -.1], [-.1, -.1], [-.1, .1]])
    depth = np.ones((4, 32))
    return dict(near=depth, far=depth * 2, prob=depth * .8, centers=stations, rays=rays,
                opening_mask=depth > 0, ceiling=np.ones(4)*2.8, valid=depth > 0,
                gt=depth*1.7, continuation=depth, polygon=np.array([[-2,-2], [-2,2], [2,2], [2,-2]]))


def test_holdout_houses_and_view_order(tmp_path):
    split = dict(train=["a/1"], val=["b/3"], target_val=["c/5"], target_train=["d/2"],
                 test=["e/4"], simple_test=[], hidden_test=[], target_test=["e/4"])
    (tmp_path / "manifest.json").write_text(json.dumps(split))
    assert manifest(tmp_path) == split
    split["target_train"] = ["a/5"]
    (tmp_path / "manifest.json").write_text(json.dumps(split))
    with pytest.raises(ValueError, match="household overlap"):
        manifest(tmp_path)


def test_pose_controls_keep_annotations_out_of_network():
    sample = room()
    inputs = perturb(sample, "house/floor/room", "xy20")
    assert "continuation" not in inputs and "polygon" not in inputs
    assert np.allclose(np.linalg.norm(inputs["centers"]-sample["centers"], axis=-1), [0, .2, .2, .2])
    rotated = perturb(sample, "house/floor/room", "yaw5")
    assert np.allclose(np.linalg.norm(rotated["rays"], axis=-1), 1)
    assert np.allclose(rotated["rays"][0], sample["rays"][0])
    assert perturb(sample, "house/floor/room", "views2")["far"].shape == (2, 32)


def test_roll_and_subsampling_do_not_leak_or_scramble_labels():
    samples = [room() for _ in range(4)]
    for item in samples:
        item["gt"] = item["rays"][..., 0] + 3 + item["centers"][:, :1]
        item["continuation"][:, :8] = 0
    batch = to_tensors(samples, INPUTS + ("gt", "valid", "continuation"), "cpu")
    changed = augment(batch)
    torch.testing.assert_close(changed["gt"], 3 + changed["rays"][..., 0] + changed["centers"][..., :1])
    assert set(model_inputs(batch)) == set(INPUTS)
    train = ["a/1", "a/2", "b/3", "b/4"]
    subset = supervision(batch, train, .5, False)
    kept = (subset["continuation"] >= 0).any(-1).any(-1)
    assert kept.sum() == 2 and kept[0] == kept[1] and kept[2] == kept[3]
    shuffled = supervision(batch, train, 1., True)
    assert (shuffled["continuation"] == 1).sum() == (batch["continuation"] == 1).sum()
    assert not torch.equal(shuffled["continuation"], batch["continuation"])


def test_clustered_comparison_excludes_missing_and_counts_homes():
    def rows(x):
        return {"a/1": dict(view_ids=["1"], iou2d=x, score_status="ok"),
                "a/2": dict(view_ids=["2"], iou2d=.5, score_status="ok"),
                "b/1": dict(view_ids=["3"], iou2d=None, score_status="missing")}
    average = room_average([rows(.2), rows(.4), rows(.6)])
    r = paired_delta(average, rows(np.float64(.2)), list(average), "iou2d")
    json.dumps(r, allow_nan=False)
    assert r["n"] == 2 and r["houses"] == 1 and r["delta"] == pytest.approx(.1)
    assert r["ci95"] is None


def test_training_resume_exact_cpu(tmp_path):
    rooms = [room() for _ in range(3)]
    data = to_tensors(rooms, INPUTS + ("gt", "valid", "continuation"), "cpu")
    config = {"epochs": 3, "batch_size": 2, "amp": False}
    with ThreadPoolExecutor(1) as pool:
        torch.manual_seed(9)
        train_one(ContinuationModel("T3"), "T3", 9, tmp_path/"full", config, data, data, rooms, pool)
        torch.manual_seed(9)
        class Interrupt:
            calls = 0

            def map(self, fn, jobs, chunksize):
                self.calls += 1
                if self.calls == 2:
                    raise InterruptedError()
                return pool.map(fn, jobs)
        with pytest.raises(InterruptedError):
            train_one(ContinuationModel("T3"), "T3", 9, tmp_path/"resumed", config,
                      data, data, rooms, Interrupt())
        train_one(ContinuationModel("T3"), "T3", 9, tmp_path/"resumed", config, data, data, rooms, pool)
    original = torch.load(tmp_path/"full/last.pt", map_location="cpu")
    resumed = torch.load(tmp_path/"resumed/last.pt", map_location="cpu")
    for key, value in original["model"].items():
        torch.testing.assert_close(value, resumed["model"][key], atol=0., rtol=0.)


def test_decoupling_keeps_identical_depth_and_isolates_classification_gradient():
    from .decoupled import Decoupled
    model = Decoupled().eval()
    reference = ContinuationModel("T3").eval()
    reference.load_state_dict(model.state_dict())
    batch = to_tensors([room()], INPUTS + ("gt", "valid", "continuation"), "cpu")
    result = model(model_inputs(batch))
    torch.testing.assert_close(result["depth"], reference(model_inputs(batch))["depth"])
    model.loss(batch, result)["bce"].backward()
    gradients = model.readout[-1].weight.grad.abs().sum(-1)
    assert gradients[0] == gradients[1] == 0
    assert gradients[2] > 0 and model.encoder[0].weight.grad.abs().sum() > 0
