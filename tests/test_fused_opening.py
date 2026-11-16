import inspect
import numpy as np
import pytest
import torch

from portallayout.opening_benchmark.circular import CircularInterval
from portallayout.opening_benchmark.fused_model import FusedOpeningModel, generate_candidates
from portallayout.opening_benchmark.fused_training import center_targets, fused_loss
from portallayout.opening_benchmark.metrics import instance_assignment
from portallayout.opening_benchmark.data import validate_public_input


def make_model():
    torch.manual_seed(123)
    return FusedOpeningModel(feature_dim=8, spatial_dim=16, hidden_dim=16, descriptor_dim=32).eval()


def input_tensors():
    torch.manual_seed(2)
    return (torch.randn(1, 16, 8), torch.randn(1, 16, 4, 8),
            torch.rand(1, 16) + 1, torch.rand(1, 16) + 1, torch.ones(1))


def test_old_a_exact_with_initial_residuals_and_missing_geometry():
    model = make_model()
    f1, f2, enc, ext, ratio = input_tensors()
    with torch.no_grad():
        expected = model.legacy(f1, enc, ext)['opening_logits']
        actual = model(f1, f2, enc, ext, ratio)['opening_logits']
        torch.testing.assert_close(actual, expected)
        enc[0, 0], ext[0, 1], ratio[0] = float('nan'), 0., float('nan')
        output = model(f1, f2, enc, ext, ratio)
        assert torch.isfinite(output['opening_probability']).all()
        assert not output['geometry_valid'][0, 0]
        assert not output['geometry_valid'][0, 1]
        assert not output['structure_valid'].any()


def test_circular_candidates_seam_narrow_nms_and_empty():
    p = np.zeros(16)
    p[[15, 0]] = .9
    center = np.zeros(16)
    center[0], center[4], center[6] = .95, .9, .85
    width = np.full(16, .0125)
    offset = np.zeros(16)
    result = generate_candidates(p, center, width, offset, threshold=.5, center_threshold=.5)
    assert any(x['wraps_seam'] for x in result['candidates'])
    assert len([x for x in result['candidates'] if x['candidate_source'] == 'center_width']) == 3
    assert min(CircularInterval.from_record(x).width for x in result['candidates']) < 1 / 16
    result = generate_candidates(np.zeros(16), np.zeros(16), width, offset, .5, .5)
    assert not result['candidates'] and not result['before_dedup']
    p = np.zeros(16); p[2:4] = .9
    center = np.zeros(16); center[2] = .9
    width[2] = 2/16
    offset[2] = .5
    result = generate_candidates(p, center, width, offset, .5, .5, nms_iou=.8)
    assert len(result['before_dedup']) == 2
    assert len(result['candidates']) == 1
    assert result['dropped'][0]['reason'] == 'circular_nms'


def test_adjacent_gt_not_merged_and_one_to_one():
    gt = [{'instance_id': 'a', 'category': 'door', 'u_start': .9, 'u_end': .95},
          {'instance_id': 'b', 'category': 'opening', 'u_start': .95, 'u_end': .99}]
    center, width, _, valid, instances, collisions = center_targets({'instances': gt}, 256)
    assert center.sum() == len(instances) == valid.sum() == 2
    assert collisions == 0 and width.max() < .1
    wide = [{'candidate_id': 'wide', 'u_start': .9, 'u_end': .99}]
    assert len(instance_assignment(gt, wide, .4)) == 1


def test_objects_empty_and_prediction_only_interface():
    model = make_model()
    f1, f2, enc, ext, ratio = input_tensors()
    prediction = model(f1, f2, enc, ext, ratio)
    empty = model.encode_objects(f1, f2, prediction, [[]], enc, ext, ratio)
    assert empty['descriptors'].shape == (1, 0, 32)
    item = {'candidate_id': 'c', 'u_start': .95, 'u_end': .05}
    output = model.encode_objects(f1, f2, prediction, [[item]], enc, ext, ratio)
    assert output['descriptors'].shape == (1, 1, 32)
    assert torch.isfinite(output['descriptors']).all()
    signature = str(inspect.signature(model.forward)) + str(inspect.signature(model.encode_objects))
    assert 'label' not in signature and 'ground_truth' not in signature


def test_invalid_predictions_fail_explicitly():
    p = np.zeros(8); p[0] = np.nan
    with pytest.raises(ValueError):
        generate_candidates(p, np.zeros(8), np.full(8, .1), np.zeros(8))


def test_empty_target_image_has_finite_training_loss_and_gradient():
    model = make_model().train()
    f1, f2, enc, ext, ratio = input_tensors()
    batch = {'feature_1d': f1, 'feature_2d': f2, 'enclosed': enc, 'extended': ext,
             'ratio': ratio, 'target': torch.zeros(1, 16), 'center': torch.zeros(1, 16),
             'width': torch.zeros(1, 16), 'offset': torch.zeros(1, 16),
             'regvalid': torch.zeros(1, 16, dtype=torch.bool), 'instances': [[]], 'collisions': [0]}
    loss, _ = fused_loss(model, batch, torch.device('cpu'))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.center.weight.grad is not None
    assert torch.isfinite(model.center.weight.grad).all()


def test_public_inference_schema_rejects_ground_truth_fields():
    record = {'schema_version': 'opening-benchmark.input.v1', 'pano_id': '0001/panos/a.jpg',
              'house_id': '0001', 'floor_id': 'floor_01', 'image_relative_path': '0001/panos/a.jpg'}
    assert validate_public_input(record) == record
    with pytest.raises(ValueError):
        validate_public_input(dict(record, instances=[{'category': 'door'}]))
