"""Prediction-only object export, deliberately independent of label readers."""
from __future__ import annotations

import math
import numpy as np
import torch

from .circular import CircularInterval
from .fused_model import FusedOpeningModel, generate_candidates


def load_fused_checkpoint(path, device='cpu'):
    checkpoint = torch.load(path, map_location='cpu')
    if checkpoint.get('schema_version') != 'opening-fusion.checkpoint.v1':
        raise ValueError('not a fused opening checkpoint')
    model = FusedOpeningModel(mode=checkpoint['mode'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.to(device).eval(), checkpoint


def objects_from_prediction(model, identity, feature_1d, feature_2d, enclosed, extended,
                            ratio, prediction, candidates):
    """Describe predictions using predicted depth; absent wall assignment remains null."""
    with torch.inference_mode():
        encoded = model.encode_objects(feature_1d, feature_2d, prediction, [candidates],
                                       enclosed, extended, ratio)
    scores = encoded['score_logits'].sigmoid()[0].cpu().numpy()
    corrections = encoded['boundary_offsets'][0].cpu().numpy()
    descriptors = encoded['descriptors'][0].cpu().numpy()
    branch_valid = encoded['diagnostics'].get('branch_valid') if candidates else None
    depth = enclosed[0].detach().cpu().numpy().astype(float)
    n = len(depth)
    def point(u):
        x = u * n - .5
        left = int(math.floor(x))
        a, b = depth[left % n], depth[(left + 1) % n]
        if not np.isfinite(a) or not np.isfinite(b) or abs(a) < 1e-6 or abs(b) < 1e-6:
            return None
        d = abs(a) * (1 - (x - left)) + abs(b) * (x - left)
        theta = 2 * math.pi * (u - .5)
        return [float(d * math.sin(theta)), float(d * math.cos(theta))]
    objects = []
    for j, item in enumerate(candidates):
        original = CircularInterval.from_record(item)
        corrected = original
        boundary_status = 'not_applied'
        if model.mode == 'full' and not original.full_circle:
            start = (original.start + float(corrections[j, 0])) % 1.
            end = (original.end + float(corrections[j, 1])) % 1.
            width = (end - start) % 1.
            if 1e-5 < width < .95:
                corrected = CircularInterval(start, end)
                boundary_status = 'applied_unverified'
            else:
                boundary_status = 'invalid_correction_retained_original'
        points = None if corrected.full_circle else [point(corrected.start), point(corrected.end)]
        geometry_valid = points is not None and all(x is not None for x in points)
        if not np.isfinite(descriptors[j]).all() or not math.isfinite(float(scores[j])):
            raise ValueError('nonfinite object descriptor or confidence')
        objects.append({'pano_id': identity['pano_id'], 'house_id': identity['house_id'],
                        'floor_id': identity['floor_id'], 'candidate_id': item['candidate_id'],
                        'candidate_interval': original.as_dict(), 'interval': corrected.as_dict(),
                        'candidate_score': item['score'],
                        'object_score': float(scores[j]) if model.mode == 'full' else None,
                        'descriptor': descriptors[j].tolist(),
                        'descriptor_training': 'single_image_only' if model.mode == 'full' else 'untrained_ablation',
                        'boundary_status': boundary_status,
                        'source': item.get('candidate_source'),
                        'geometry': {'status': 'predicted_depth_endpoints' if geometry_valid else 'unknown',
                                     'endpoints_local_xz': points if geometry_valid else None,
                                     'units': 'camera_height_normalized', 'metric_scale': None,
                                     'wall_segment': None},
                        'validity': {'geometry': geometry_valid,
                                     'representation_branches': branch_valid[0, j].cpu().tolist()
                                     if branch_valid is not None else None}})
    return objects


def infer_dense(model, tensors):
    feature_1d, feature_2d, enclosed, extended, ratio = tensors
    with torch.inference_mode():
        output = model(feature_1d, feature_2d, enclosed, extended, ratio)
    dense = {'probability': output['opening_probability'][0].cpu().tolist(),
             'center_probability': output['center_logits'][0].sigmoid().cpu().tolist(),
             'width': output['width'][0].cpu().tolist(),
             'offset': output['center_offset'][0].cpu().tolist(),
             'geometry_valid_fraction': float(output['geometry_valid'].float().mean()),
             'structure_valid_fraction': float(output['structure_valid'].float().mean())}
    return output, dense


def infer_objects(model, identity, tensors, dense, output, threshold, center_threshold, nms_iou=.8):
    trace = generate_candidates(dense['probability'], dense['center_probability'], dense['width'], dense['offset'],
                                threshold=threshold, center_threshold=center_threshold, nms_iou=nms_iou)
    f1, f2, enc, ext, ratio = tensors
    objects = objects_from_prediction(model, identity, f1, f2, enc, ext, ratio, output, trace['candidates'])
    return trace, objects
