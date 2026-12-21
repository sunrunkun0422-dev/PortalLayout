"""Frozen controlled detector and decoder shared by floor and paired inference."""
import math

from .controlled_v2 import controlled_candidates
from .fused_inference import load_fused_checkpoint
from .io import read_json
from portallayout.utils.room_feature_cache import content_hash


def load_detector(checkpoint, workpoints, budget, backbone_sha256, device):
    # Use the inference forward used when freezing these calibration workpoints.
    model, payload = load_fused_checkpoint(checkpoint, device)
    record = read_json(workpoints)
    if (record.get('variant') not in ('E1', 'E2', 'E3') or
            record['variant'] != payload.get('variant') or
            record.get('checkpoint_sha256') != content_hash(checkpoint) or
            payload['contract']['backbone_checkpoint_sha256'] != backbone_sha256):
        raise ValueError('controlled workpoint, detector or backbone identity mismatch')
    point = record['workpoints'].get(budget, {})
    if point.get('status') != 'selected':
        raise ValueError('controlled candidate budget has no selected workpoint')
    limits = {k: point[k] for k in ('dense_threshold', 'center_threshold', 'nms_iou')}
    if (all(limits[k] is None for k in ('dense_threshold', 'center_threshold')) or
            any(v is not None and not (math.isfinite(v) and 0 <= v <= 1) for v in limits.values()) or
            not limits['nms_iou']):
        raise ValueError('invalid frozen thresholds')
    return model, limits


def decode_batch(output, thresholds, quality=None, refine=False):
    arrays = [x.detach().cpu().numpy() for x in (output['opening_probability'],
              output['center_logits'].sigmoid(), output['width'], output['center_offset'])]
    traces = [controlled_candidates(*row, **thresholds) for row in zip(*arrays)]
    if quality is not None:
        from .candidate_quality import calibrated_candidates
        return [calibrated_candidates(t,thresholds,quality['branches'],refine) for t in traces]
    return [t['candidates'] for t in traces]
