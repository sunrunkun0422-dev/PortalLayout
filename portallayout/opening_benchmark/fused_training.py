"""Single-view raw ZInD supervision for fused opening candidates and objects."""
from __future__ import annotations

import io
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .circular import CircularInterval, circular_iou
from .fused_model import generate_candidates
from .model import masked_opening_loss, raw_zind_supervised_tokens
from portallayout.utils.room_feature_cache import content_hash


def center_targets(label, count):
    """Keep original instances separate even when their masks touch."""
    center = np.zeros(count, np.float32)
    width = np.zeros(count, np.float32)
    offset = np.zeros(count, np.float32)
    assigned = np.zeros(count, np.int32)
    instances = []
    for item in label.get('instances', []):
        if item.get('category') not in ('door', 'opening'):
            continue
        interval = CircularInterval.from_record(item)
        if interval.full_circle:
            continue
        c = (interval.start + interval.width / 2) % 1.
        i = int(c * count) % count
        center[i] = 1.
        assigned[i] += 1
        width[i] = interval.width
        offset[i] = c * count - (i + .5)
        instances.append(item)
    regression_valid = assigned == 1
    return center, width, offset, regression_valid, instances, int((assigned > 1).sum())


class LazyFusionDataset(Dataset):
    def __init__(self, labels, index_1d, root_1d, index_2d, root_2d):
        self.root_1d, self.root_2d = Path(root_1d).resolve(), Path(root_2d).resolve()
        one = {x['pano_id']: x for x in index_1d['items']}
        two = {x['pano_id']: x for x in index_2d['items']}
        if len(one) != len(index_1d['items']) or len(two) != len(index_2d['items']):
            raise ValueError('duplicate cache identities')
        self.rows = []
        for label in labels:
            uid = label['pano_id']
            a, b = one.get(uid), two.get(uid)
            if not a or not b or a.get('status') != 'ok' or b.get('status') != 'ok':
                raise ValueError('feature missing or failed for ' + uid)
            if a['image_sha256'] != b['image_sha256']:
                raise ValueError('one- and two-dimensional inputs differ for ' + uid)
            mask, _ = raw_zind_supervised_tokens(label, 256)
            center, width, offset, regvalid, instances, collisions = center_targets(label, 256)
            self.rows.append((label, a, b, mask, center, width, offset, regvalid, instances, collisions))

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def read(root, record):
        path = (root / record['feature_file']).resolve()
        path.relative_to(root)
        data = path.read_bytes()
        import hashlib
        if hashlib.sha256(data).hexdigest() != record['feature_sha256']:
            raise ValueError('feature integrity failure: ' + str(path))
        with np.load(io.BytesIO(data), allow_pickle=False) as f:
            return {k: np.array(f[k], copy=True) for k in f.files}

    def __getitem__(self, index):
        label, a, b, mask, center, width, offset, valid, instances, collisions = self.rows[index]
        one, two = self.read(self.root_1d, a), self.read(self.root_2d, b)
        arrays = (one['feature_1d'], one['depth_enclosed'], one['depth_extended'], two['feature_2d'], two['height_ratio'])
        if not all(np.isfinite(x).all() for x in arrays):
            raise ValueError('nonfinite feature for ' + label['pano_id'])
        return {'pano_id': label['pano_id'], 'feature_1d': torch.from_numpy(one['feature_1d']).float(),
                'feature_2d': torch.from_numpy(two['feature_2d']).float(),
                'enclosed': torch.from_numpy(one['depth_enclosed']).float(),
                'extended': torch.from_numpy(one['depth_extended']).float(),
                'ratio': torch.as_tensor(two['height_ratio']).float().reshape(-1)[0],
                'target': torch.from_numpy(mask), 'center': torch.from_numpy(center),
                'width': torch.from_numpy(width), 'offset': torch.from_numpy(offset),
                'regvalid': torch.from_numpy(valid), 'instances': instances, 'collisions': collisions}


def collate(rows):
    result = {}
    for key in rows[0]:
        value = [row[key] for row in rows]
        result[key] = torch.stack(value) if torch.is_tensor(value[0]) else value
    return result


def _proposal(interval, uid, source):
    return {'candidate_id': uid, **interval.as_dict(), 'category': 'unknown',
            'score': 1., 'candidate_source': source}


def training_proposals(prediction, instances, include_gt=True, limit=24):
    """Training-only GT jitter plus prediction proposals; labels never enter model.forward."""
    proposals, object_labels, corrections = [], [], []
    p = prediction['opening_probability'].detach().cpu().numpy()
    c = prediction['center_logits'].detach().sigmoid().cpu().numpy()
    w = prediction['width'].detach().cpu().numpy()
    offset = prediction['center_offset'].detach().cpu().numpy()
    for row_index, gt in enumerate(instances):
        row = []
        if include_gt:
            for i, item in enumerate(gt):
                iv = CircularInterval.from_record(item)
                if iv.full_circle:
                    continue
                # Reproducible global Python RNG is saved in checkpoints.
                shift = random.uniform(-.15, .15) * iv.width
                scale = random.uniform(.8, 1.2)
                width = max(1e-5, min(.95, iv.width * scale))
                mid = (iv.start + iv.width / 2 + shift) % 1.
                row.append(_proposal(CircularInterval((mid-width/2) % 1., (mid+width/2) % 1.),
                                     'gt_jitter_{}'.format(i), 'training_gt_jitter'))
        generated = generate_candidates(p[row_index], c[row_index], w[row_index], offset[row_index],
                                         threshold=.3, center_threshold=.1, max_candidates=limit)
        row.extend(generated['candidates'])
        if not row:
            start = random.random()
            row.append(_proposal(CircularInterval(start, (start + .05) % 1.), 'random_negative', 'training_random'))
        row = row[:limit]
        scores, deltas = [], []
        for proposal in row:
            iv = CircularInterval.from_record(proposal)
            ranked = sorted(((circular_iou(iv, CircularInterval.from_record(x)), x) for x in gt),
                            key=lambda x: -x[0])
            best, target = ranked[0] if ranked else (0., None)
            if best >= .5:
                t = CircularInterval.from_record(target)
                delta = [((t.start - iv.start + .5) % 1.) - .5,
                         ((t.end - iv.end + .5) % 1.) - .5]
                scores.append(1.)
                deltas.append(delta)
            elif best < .2:
                scores.append(0.)
                deltas.append([0., 0.])
            else:
                scores.append(-1.)
                deltas.append([0., 0.])
        proposals.append(row)
        object_labels.append(scores)
        corrections.append(deltas)
    return proposals, object_labels, corrections


def fused_loss(model, batch, device, training=True):
    fields = ('feature_1d', 'feature_2d', 'enclosed', 'extended', 'ratio', 'target',
              'center', 'width', 'offset', 'regvalid')
    x = {k: batch[k].to(device, non_blocking=True) for k in fields}
    prediction = model(x['feature_1d'], x['feature_2d'], x['enclosed'], x['extended'], x['ratio'])
    mask_loss = masked_opening_loss(prediction['opening_logits'], x['target'], torch.ones_like(x['target'], dtype=torch.bool))['loss_total']
    center_loss = F.binary_cross_entropy_with_logits(prediction['center_logits'], x['center'],
                                                     pos_weight=x['center'].new_tensor(32.))
    active = x['regvalid']
    if active.any():
        width_loss = F.smooth_l1_loss(prediction['width'][active] * 256, x['width'][active] * 256)
        offset_loss = F.smooth_l1_loss(prediction['center_offset'][active], x['offset'][active])
    else:
        width_loss = prediction['width'].sum() * 0.
        offset_loss = prediction['center_offset'].sum() * 0.
    score_loss = boundary_loss = mask_loss.new_zeros(())
    if model.mode == 'full':
        proposals, labels, deltas = training_proposals(prediction, batch['instances'], include_gt=training)
        obj = model.encode_objects(x['feature_1d'], x['feature_2d'], prediction, proposals,
                                   x['enclosed'], x['extended'], x['ratio'])
        shape = obj['score_logits'].shape
        score_target = obj['score_logits'].new_full(shape, -1.)
        boundary_target = obj['boundary_offsets'].new_zeros(shape + (2,))
        for i, (scores, offsets) in enumerate(zip(labels, deltas)):
            score_target[i, :len(scores)] = score_target.new_tensor(scores)
            boundary_target[i, :len(scores)] = boundary_target.new_tensor(offsets)
        known = (score_target >= 0) & obj['valid']
        positive = score_target == 1
        score_loss = (F.binary_cross_entropy_with_logits(obj['score_logits'][known], score_target[known])
                      if known.any() else obj['score_logits'].sum() * 0.)
        boundary_loss = (F.smooth_l1_loss(obj['boundary_offsets'][positive] * 256, boundary_target[positive] * 256)
                         if positive.any() else obj['boundary_offsets'].sum() * 0.)
    total = mask_loss + center_loss + .05 * width_loss + offset_loss + .5 * score_loss + .05 * boundary_loss
    return total, {'total': float(total.detach()), 'mask': float(mask_loss.detach()),
                   'center': float(center_loss.detach()), 'width': float(width_loss.detach()),
                   'offset': float(offset_loss.detach()), 'object_score': float(score_loss.detach()),
                   'object_boundary': float(boundary_loss.detach()),
                   'center_collision_tokens': sum(batch['collisions'])}
