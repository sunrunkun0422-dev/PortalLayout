"""Fit branch quality and endpoint residuals on complete, reviewed fit images."""
import numpy as np
from sklearn.isotonic import IsotonicRegression

from .circular import CircularInterval, circular_iou
from .metrics import unresolved_target
from .semantics import target_instance


def fit_quality(labels, proposals):
    samples, residuals = {}, {}
    for label in labels:
        if label['annotation_complete'] != 'confirmed' or any(unresolved_target(i) for i in label['instances']):
            continue
        targets = [CircularInterval.from_record(i) for i in label['instances'] if target_instance(i)]
        for item in proposals.get(label['pano_id'], []):
            branch = item['candidate_source']
            iv = CircularInterval.from_record(item)
            best = max(targets, key=lambda gt: circular_iou(iv, gt), default=None)
            positive = best is not None and circular_iou(iv, best) >= .5
            samples.setdefault(branch, []).append((item['score'], int(positive)))
            if positive and not (iv.full_circle or best.full_circle):
                residuals.setdefault(branch, []).append([((g-p+.5)%1-.5)/iv.width
                    for g,p in ((best.start,iv.start),(best.end,iv.end))])
    branches = {}
    for branch, rows in samples.items():
        scores, outcomes = np.asarray(rows).T
        if len(np.unique(outcomes)) < 2:
            raise ValueError('insufficient positive and negative support: '+branch)
        reg = IsotonicRegression(out_of_bounds='clip').fit(scores,outcomes)
        offsets = residuals.get(branch, [])
        branches[branch] = dict(x=reg.X_thresholds_.tolist(), y=reg.y_thresholds_.tolist(),
            support=len(rows), positives=int(outcomes.sum()), endpoint_support=len(offsets),
            relative_offsets=np.median(offsets, axis=0).tolist() if offsets else None)
    if not branches:
        raise ValueError('no usable reviewed fit proposals')
    return branches


def calibrated_candidates(trace, thresholds, branches, refine=False):
    """Rank before circular suppression; optionally refine the same retained instances."""
    candidates = []
    for item in trace['before_dedup']:
        branch = branches[item['candidate_source']]
        quality = float(np.interp(item['score'],branch['x'],branch['y']))
        candidates.append(dict(item,raw_score=item['score'], score=quality))
    kept = []
    for item in sorted(candidates,key=lambda c:(-c['score'],c['candidate_id'])):
        iv = CircularInterval.from_record(item)
        if all(circular_iou(iv,CircularInterval.from_record(c)) < thresholds['nms_iou'] for c in kept):
            kept.append(item)
    if refine:
        for item in kept:
            iv = CircularInterval.from_record(item)
            offsets = branches[item['candidate_source']]['relative_offsets']
            if offsets and not iv.full_circle:
                width = iv.width*(1+offsets[1]-offsets[0])
                if 0 < width < 1:
                    start = (iv.start + iv.width*offsets[0])%1
                    corrected = CircularInterval(start,(start+width)%1)
                    item.update(before_refinement=iv.as_dict(), **corrected.as_dict())
    return kept
