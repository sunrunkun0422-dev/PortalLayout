"""Single-image opening detector and objects; its forward API accepts no labels."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from portallayout.models.cross_scene_matcher import OpeningSignalHead
from portallayout.models.opening_representation import (
    OpeningRepresentationEncoder, OpeningRepresentationConfig, PredictedOpeningGeometry,
    RepresentationCandidates, circular_grid_sample,
)
from .adapters import probability_candidates
from .circular import CircularInterval, circular_iou


DETECTION_MODES = ('legacy', 'visual', 'visual_structure', 'visual_structure_geometry', 'full')


def _safe_depth(depth):
    valid = torch.isfinite(depth) & (depth.abs() > 1e-6)
    return torch.where(valid, depth.abs(), torch.ones_like(depth)), valid


class FusedOpeningModel(nn.Module):
    """Residual multimodal detector and single-image-supervised object head.

    The original detector is a complete submodule: loading its state is strict,
    and zero-initialized residual logits preserve its original valid-depth output.
    Modes are independent training configurations, not post-hoc claims of causal
    feature importance. The legacy baseline already consumes depth.
    """
    def __init__(self, feature_dim=512, spatial_dim=1024, hidden_dim=128,
                 kernel_size=5, prior_strength=4., prior_relative_scale=.1,
                 mode='full', descriptor_dim=256):
        super().__init__()
        if mode not in DETECTION_MODES:
            raise ValueError('unknown fusion mode')
        self.mode = mode
        self.legacy = OpeningSignalHead(feature_dim, hidden_dim, kernel_size,
                                        prior_strength, prior_relative_scale)
        self.spatial_projection = nn.Sequential(nn.Conv2d(spatial_dim, 64, 1), nn.GELU())
        self.visual = nn.Sequential(nn.Conv1d(64, hidden_dim, 1), nn.GELU())
        self.structure = nn.Sequential(nn.Conv1d(128, hidden_dim, 1), nn.GELU())
        self.geometry = nn.Sequential(nn.Conv1d(5, hidden_dim, 1), nn.GELU())
        self.base = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_dim), nn.GELU())
        self.gates = nn.Parameter(torch.full((3,), -2.))
        self.residual_logits = nn.ModuleList([nn.Conv1d(hidden_dim, 1, 1) for _ in range(3)])
        for layer in self.residual_logits:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.center = nn.Conv1d(hidden_dim, 1, 1)
        self.center_offset = nn.Conv1d(hidden_dim, 1, 1)
        self.width = nn.Conv1d(hidden_dim, 1, 1)
        nn.init.constant_(self.center.bias, -4.)
        nn.init.constant_(self.width.bias, math.log(.08 / .92))
        self.encoder = OpeningRepresentationEncoder(OpeningRepresentationConfig(
            feature_1d_dim=feature_dim, feature_2d_dim=spatial_dim, descriptor_dim=descriptor_dim))
        self.object_score = nn.Linear(descriptor_dim, 1)
        self.object_boundary = nn.Linear(descriptor_dim, 2)
        nn.init.zeros_(self.object_boundary.weight)
        nn.init.zeros_(self.object_boundary.bias)

    def initialize_legacy(self, checkpoint):
        if checkpoint.get('schema_version') != 'opening-benchmark.head-checkpoint.v1' or checkpoint.get('model_type') != 'A':
            raise ValueError('expected an A opening-benchmark head checkpoint')
        self.legacy.load_state_dict(checkpoint['state_dict'], strict=True)

    def forward(self, feature_1d, feature_2d, depth_enclosed, depth_extended, height_ratio):
        if feature_1d.ndim != 3 or feature_2d.ndim != 4:
            raise ValueError('invalid single-image feature tensors')
        b, n, _ = feature_1d.shape
        if feature_2d.shape[0] != b or depth_enclosed.shape != (b, n) or depth_extended.shape != (b, n):
            raise ValueError('inconsistent batch or depth dimensions')
        enc, enc_valid = _safe_depth(depth_enclosed)
        ext, ext_valid = _safe_depth(depth_extended)
        paired = enc_valid & ext_valid
        # Neutral equal depths suppress the prior at invalid pixels without rejecting detections.
        enc_legacy = torch.where(paired, enc, torch.ones_like(enc))
        ext_legacy = torch.where(paired, ext, torch.ones_like(ext))
        output = self.legacy(feature_1d, enc_legacy, ext_legacy)
        spatial = self.spatial_projection(feature_2d)
        u = (torch.arange(n, dtype=feature_1d.dtype, device=feature_1d.device) + .5) / n
        u = u[None].expand(b, -1)
        cols = circular_grid_sample(spatial.mean(dim=2, keepdim=True),
                                    torch.stack((u, torch.full_like(u, .5)), -1)).transpose(1, 2)
        vis = self.visual(cols)
        ratio = height_ratio.reshape(b)
        ratio_valid = torch.isfinite(ratio) & (ratio > 1e-6)
        safe_ratio = torch.where(ratio_valid, ratio, torch.ones_like(ratio))
        floor_v = .5 + torch.atan2(torch.ones_like(enc), enc) / math.pi
        ceil_v = .5 - torch.atan2(safe_ratio[:, None].expand_as(enc), enc) / math.pi
        uv = torch.stack((u, floor_v), -1)
        floor = circular_grid_sample(spatial, uv).transpose(1, 2)
        ceiling = circular_grid_sample(spatial, torch.stack((u, ceil_v), -1)).transpose(1, 2)
        structural_valid = enc_valid & ratio_valid[:, None]
        structure = self.structure(torch.cat((floor, ceiling), 1)) * structural_valid[:, None]
        gradient = torch.log(enc) - torch.roll(torch.log(enc), 1, dims=1)
        gradient_valid = enc_valid & torch.roll(enc_valid, 1, dims=1)
        geometry_input = torch.stack((torch.where(paired, torch.log(ext / enc).clamp(-4, 4), 0.),
                                      torch.where(gradient_valid, gradient.clamp(-4, 4), 0.),
                                      paired.float(), enc_valid.float(), structural_valid.float()), 1)
        geometry = self.geometry(geometry_input)
        branches = (vis, structure, geometry)
        stage = DETECTION_MODES.index(self.mode)
        hidden = self.base(feature_1d).transpose(1, 2)
        # The legacy prior equals -strength/2 for equal depths. With missing
        # geometry remove that prior entirely instead of treating missing as a
        # negative geometric observation.
        logits = output['opening_logits'] + (~paired).to(feature_1d.dtype) * (self.legacy.prior_strength / 2)
        for i, branch in enumerate(branches):
            if stage >= i + 1:
                gate = torch.sigmoid(self.gates[i])
                hidden = hidden + gate * branch
                logits = logits + gate * self.residual_logits[i](branch).squeeze(1)
        output.update(opening_logits=logits, opening_probability=torch.sigmoid(logits),
                      center_logits=self.center(hidden).squeeze(1),
                      center_offset=.5 * torch.tanh(self.center_offset(hidden).squeeze(1)),
                      width=torch.sigmoid(self.width(hidden).squeeze(1)).clamp(1e-5, 1 - 1e-5),
                      geometry_valid=paired, structure_valid=structural_valid)
        return output

    def encode_objects(self, feature_1d, feature_2d, prediction, candidates,
                       depth_enclosed, depth_extended, height_ratio):
        """Describe caller-supplied prediction candidates, never dataset labels."""
        device = feature_1d.device
        b, n, _ = feature_1d.shape
        k = max((len(row) for row in candidates), default=0)
        tokens = torch.zeros((b, k, 2), dtype=torch.long, device=device)
        valid = torch.zeros((b, k), dtype=torch.bool, device=device)
        ids = []
        for row_index, row in enumerate(candidates):
            row_ids = []
            for j, item in enumerate(row):
                interval = CircularInterval.from_record(item)
                start = int(math.floor(interval.start * n)) % n
                span = n if interval.full_circle else min(n, max(1, int(math.ceil(interval.width * n + (interval.start * n - math.floor(interval.start * n)) - 1e-9))))
                tokens[row_index, j] = torch.tensor((start, (start + span - 1) % n), device=device)
                valid[row_index, j] = True
                row_ids.append(str(item['candidate_id']))
            ids.append(tuple(row_ids + [None] * (k - len(row_ids))))
        attrs = feature_1d.new_zeros((b, k, 6))
        attr_valid = torch.zeros((b, k, 6), dtype=torch.bool, device=device)
        # Approximate endpoint-to-endpoint width only from predicted depths;
        # no wall segment is invented when no polygon mapping is available.
        if k:
            endpoint_u = feature_1d.new_zeros((b, k, 2))
            for i, row in enumerate(candidates):
                for j, item in enumerate(row):
                    endpoint_u[i, j] = feature_1d.new_tensor([item['u_start'], item['u_end']])
            safe, depth_valid = _safe_depth(depth_enclosed)
            uv = torch.stack((endpoint_u, torch.full_like(endpoint_u, .5)), -1)
            endpoint_depth = circular_grid_sample(safe[:, None, None], uv)[..., 0]
            endpoints_valid = circular_grid_sample(depth_valid[:, None, None].float(), uv)[..., 0] > .9999
            theta = 2 * math.pi * (endpoint_u - .5)
            points = torch.stack((theta.sin(), theta.cos()), -1) * endpoint_depth[..., None]
            endpoint_width = (points[:, :, 1] - points[:, :, 0]).norm(dim=-1)
            usable = valid & endpoints_valid.all(-1) & torch.isfinite(endpoint_width) & (endpoint_width > 1e-6)
            attrs[..., 0] = torch.where(usable, endpoint_width, torch.zeros_like(endpoint_width))
            attr_valid[..., 0] = usable
        geometry = PredictedOpeningGeometry(depth_enclosed, depth_extended, height_ratio, attrs, attr_valid)
        output = self.encoder(feature_1d, feature_2d, prediction['opening_probability'],
                              RepresentationCandidates(tokens, valid, tuple(ids)), geometry,
                              return_diagnostics=True)
        return {'descriptors': output.descriptors, 'valid': output.valid_mask,
                'score_logits': self.object_score(output.descriptors).squeeze(-1),
                'boundary_offsets': .25 * torch.tanh(self.object_boundary(output.descriptors)),
                'diagnostics': output.diagnostics}


def generate_candidates(probability, center_probability, width, offset, threshold=.5,
                        center_threshold=.3, nms_iou=.8, max_candidates=None):
    """Prediction-only continuous circular candidates with an auditable NMS trace."""
    p, c, w, off = (np.asarray(x, dtype=np.float64) for x in
                     (probability, center_probability, width, offset))
    if p.ndim != 1 or any(x.shape != p.shape or not np.isfinite(x).all() for x in (c, w, off)):
        raise ValueError('invalid dense predictions')
    if not np.isfinite(p).all() or not 0 <= threshold <= 1 or not 0 <= center_threshold <= 1 or not 0 <= nms_iou <= 1:
        raise ValueError('invalid thresholds or predictions')
    if np.any((p < 0) | (p > 1)) or np.any((c < 0) | (c > 1)) or np.any((w <= 0) | (w >= 1)):
        raise ValueError('prediction outside allowed range')
    raw, width_dropped = probability_candidates(p, threshold, min_width=1)
    for item in raw:
        item['candidate_source'] = 'dense_component'
    n = len(p)
    peaks = np.flatnonzero((c >= center_threshold) & (c > np.roll(c, 1)) & (c >= np.roll(c, -1)))
    for i in peaks:
        center = ((i + .5 + off[i]) / n) % 1.
        interval = CircularInterval((center - w[i] / 2) % 1., (center + w[i] / 2) % 1.)
        raw.append({'candidate_id': 'center_{}'.format(i), **interval.as_dict(), 'category': 'unknown',
                    'score': float(c[i]), 'candidate_source': 'center_width',
                    'raw_coordinates': {'center_token': int(i), 'center_u': float(center),
                                        'width_turns': float(w[i]), 'offset_tokens': float(off[i])}})
    raw.sort(key=lambda x: (-x['score'], x['candidate_id']))
    kept, dropped = [], list(width_dropped)
    for item in raw:
        duplicate = next((x for x in kept if circular_iou(CircularInterval.from_record(item),
                                                           CircularInterval.from_record(x)) >= nms_iou), None)
        if duplicate is not None:
            dropped.append(dict(item, reason='circular_nms', retained_id=duplicate['candidate_id']))
        elif max_candidates is not None and len(kept) >= max_candidates:
            dropped.append(dict(item, reason='candidate_cap'))
        else:
            kept.append(item)
    return {'before_dedup': raw, 'candidates': kept, 'dropped': dropped}
