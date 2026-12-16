import json
import numpy as np
import pytest
import torch
from shapely.geometry import box, Polygon

from experiments.polylayout_continuation.test_geometry import _room
from experiments.polylayout_continuation.test_experiment import room
from portallayout.continuation import verify, floor, learning, scoring
from portallayout.continuation.inputs import old, windows, public


def test_mutually_exclusive_labels():
    ground = np.array([4.0, 5.0, 8.0, 4.4, 4.0, 4.0])
    n, f, b = verify.targets(
        np.full(6, 4.0),
        np.array([5.0, 5.0, 5.0, 5.0, 4.1, 5.0]),
        ground,
        np.array([True] * 5 + [False]),
    )
    assert np.array_equal(n, [1, 0, 0, 0, 0, 0])
    assert np.array_equal(f, [0, 1, 0, 0, 0, 0])
    assert np.array_equal(b, [0, 0, 1, 0, 0, 0])


def test_support_at_seam_and_occlusion_abstention():
    obs = public(room())
    obs["near"][:] = 1
    obs["far"][:] = 1
    obs["far"][0, [0, -1]] = 4
    depth = obs["far"].copy()
    v, mask, _ = verify.verify(obs, depth)
    assert mask[0, 0] and mask[0, -1]
    assert v[0, 0] == 1
    obs["near"][1:] = obs["far"][1:] = 0.2
    assert not verify.verify(obs, depth)[1].any()
    obs["near"][1:] = obs["far"][1:] = 4
    assert not verify.verify(obs, depth)[1].any()
    obs["near"][1:] = obs["far"][1:] = 1
    obs["near"][2] = obs["far"][2] = 2
    assert not verify.verify(obs, depth)[1].any()


def test_fixed_initialization_preserves_wall_count_and_identity():
    obs = public(_room())
    d = obs["near"]
    base = verify.geometry.solve(obs, "T2", d, np.ones_like(d))
    other = verify.fixed_fit(obs, d, d, base)
    np.testing.assert_allclose(base["polygon"], other["polygon"], atol=1e-7)
    changed = d.copy()
    changed[0, :64] *= 1.25
    assert len(verify.fixed_fit(obs, d, changed, base)["polygon"]) == len(base["polygon"])
    fits, new, info, _ = verify.variants(obs, d)
    assert info["changed"] == 0 and fits["adaptive"] is fits["base"]
    np.testing.assert_array_equal(d, new)


@pytest.mark.parametrize("arm", learning.ARMS)
def test_loss_masks_and_shared_architecture(arm):
    s = room()
    s["gt"][:, :8] = 1.0
    s["gt"][:, 8:16] = 2.0
    s["continuation"][:, 8:] = 0
    x = old.to_tensors([s], old.INPUTS + old.LABELS, "cpu")
    torch.manual_seed(71)
    net = learning.ReliabilityModel(arm).eval()
    out = net(old.model_inputs(x))
    torch.manual_seed(71)
    ref = learning.ContinuationModel("T2").eval()
    torch.testing.assert_close(out["depth"], ref(old.model_inputs(x))["depth"])
    losses = net.loss(x, out)
    losses["total"].backward()
    assert (net.boundary.weight.grad is not None) == (arm in ("combined", "shifted", "interface"))
    assert bool(net.readout[1].weight.grad[-1].abs().sum() > 0) == (
        arm in ("reliable", "combined", "shifted")
    )
    x["valid"][:] = False
    assert net.loss(x, out)["total"] == 0


def test_one_contribution_per_camera_and_no_truth_fields():
    s = room()
    assert "gt" not in public(s)
    s["centers"] = np.arange(22).reshape(11, 2)
    picks = windows(s)
    assert picks.shape == (11, 4)
    assert np.array_equal(picks[:, 0], np.arange(11))
    assert all(len(set(row)) == 4 for row in picks)


def test_floor_constraints_and_missing_denominator():
    pred = {"left": box(0, 0, 2, 2), "right": box(1.8, 0, 4, 2)}
    samples = {
        key: dict(
            centers=np.array([[v.centroid.x, 1.0]]), points=np.array([[1.9, 0.5], [1.9, 1.5]])
        )
        for key, v in pred.items()
    }
    gt = dict(pred, missing=box(4, 0, 5, 2))
    for mode in ["overlap", "walls", "joint"]:
        fixed, diag = floor.refine(pred, samples, mode)
        assert diag["updates"] > 0
        assert all(p.is_valid and p.contains(pred[k].centroid) for k, p in fixed.items())
        result = floor.measure(gt, fixed)
        assert result["overlap"] < floor.measure(gt, pred)["overlap"]
        assert result["missing"] == ["missing"] and result["rooms"] == 3
        assert result["missed"] >= 2


def test_undefined_ray_denominators_are_missing():
    sample = room()
    sample["valid"][:] = False
    stats = scoring.ray_metrics(sample, sample["near"])
    assert stats["extreme"] is None and stats["retention_counts"] == [0, 0]
    json.dumps(stats, allow_nan=False)


def test_seed_complete_pairing_and_relative_effect():
    from portallayout.continuation.reporting import seed_means, paired

    source = {"a/one": dict(overlap=2.0), "a/two": dict(overlap=3.0), "b/one": dict(overlap=1.0)}
    current = {"a/one": dict(overlap=1.0), "a/two": dict(overlap=None), "b/one": dict(overlap=1.0)}
    merged = seed_means([source, current], ["overlap"])
    assert merged["a/two"]["overlap"] is None
    effect = paired(source, merged, list(source), "overlap", 100)
    assert (effect["n"], effect["houses"], effect["improved"], effect["tied"]) == (2, 2, 1, 1)
    assert effect["delta"] == -0.25 and effect["relative"] == pytest.approx(-1 / 6)
    with pytest.raises(ValueError):
        seed_means([source, {}], ["overlap"])


def test_final_polygon_hits_have_correct_centers_and_first_wall():
    from portallayout.continuation.reprojection import first_hits

    s = {"centers": [[1, 1], [1.5, 1]], "rays": [[[1, 0], [-1, 0]]] * 2}
    d = first_hits(s, list(box(0, 0, 3, 3).exterior.coords[:-1]))
    np.testing.assert_allclose(d, [[2, 1], [1.5, 1.5]])


def test_no_change_outside_verified_columns_and_same_rebuild_input(monkeypatch):
    obs = public(_room())
    original = obs["near"].copy()
    corrected = original.copy()
    corrected[0, :4] *= .9
    mask = original != corrected
    monkeypatch.setattr(verify, "verify", lambda *args: (corrected, mask, {}))
    calls = []
    real = verify.geometry.solve

    def capture(sample, arm, depth, weight):
        calls.append(depth)
        return real(sample, arm, depth, weight)

    fixed = verify.fixed_fit
    fixed_inputs = []

    def capture_fixed(obs, init, updated, pred):
        fixed_inputs.append((init, updated))
        return fixed(obs, init, updated, pred)

    monkeypatch.setattr(verify.geometry, "solve", capture)
    monkeypatch.setattr(verify, "fixed_fit", capture_fixed)
    _, updated, info, _ = verify.variants(obs, original, include_review=False)
    assert calls[0] is calls[1] is fixed_inputs[0][0] is original
    assert calls[2] is fixed_inputs[0][1] is updated
    assert info["changed"] == 4 and len(calls) == 7


def test_single_camera_polygon_is_fixed_in_all_refinements():
    initial = {"multi": box(0, 0, 2, 2), "single": box(1.8, 0, 4, 2)}
    movable = {"multi": dict(centers=np.array([[1., 1.]]), points=np.array([[1.8, .5], [1.8, 1.5]]))}
    for mode in floor.MODES:
        result, _ = floor.refine(initial, movable, mode)
        assert result["single"].equals_exact(initial["single"], 0)
        assert result["multi"].area >= .9 * initial["multi"].area


def test_floor_selection_excludes_shifted_and_averages_seeds():
    from tools.score_spatial_floors import choose
    from portallayout.continuation.inputs import SEEDS

    checkpoints = {
        f"{key}_{s}": {"best_iou": .7} for key in learning.ARMS for s in SEEDS
    }
    checkpoints[f"shifted_{SEEDS[0]}"]["best_iou"] = 1.
    checkpoints[f"combined_{SEEDS[1]}"]["best_iou"] = .85
    key, scores = choose(checkpoints)
    assert key == "combined" and "shifted" not in scores
    assert scores[key] == pytest.approx(.75)
