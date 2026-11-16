#!/usr/bin/env python
"""Calibrate on one house split; evaluate once on another without retuning."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from portallayout.opening_benchmark.adapters import probability_candidates
from portallayout.opening_benchmark.circular import CircularInterval
from portallayout.opening_benchmark.fused_model import generate_candidates
from portallayout.opening_benchmark.metrics import instance_assignment
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


METHODS = ('A_initial', 'legacy', 'visual', 'visual_structure', 'visual_structure_geometry', 'full', 'C')
THRESHOLDS = (.05, .1, .15, .2, .25, .3, .35, .4, .5, .6, .7, .8, .9, .95)


def load(path):
    with open(path) as f:
        data = [json.loads(x) for x in f if x.strip()]
    result = {x['pano_id']: x for x in data}
    if len(result) != len(data):
        raise ValueError('duplicate image in ' + str(path))
    return result


def candidates(method, row, threshold=None):
    if method == 'C':
        return row.get('candidates', [])
    if method == 'A_initial':
        return probability_candidates(row['probability'], threshold, 2)[0]
    return generate_candidates(row['probability'], row['center_probability'], row['width'], row['offset'],
                               threshold=threshold, center_threshold=threshold)['candidates']


def counts(label, row, method, threshold, iou=.5):
    predictions = candidates(method, row, threshold)
    gt = [x for x in label['instances'] if x['category'] in ('door', 'opening')]
    matches = instance_assignment(gt, predictions, iou)
    found = {m['instance_id'] for m in matches}
    result = Counter(images=1, candidates=len(predictions), unmatched=len(predictions) - len(matches))
    for item in gt:
        category = item['category']
        result[category + '_gt'] += 1
        result[category + '_tp'] += int(item['instance_id'] in found)
        interval = CircularInterval.from_record(item)
        for subset, included in (('narrow', interval.width * 360 < 5.625), ('seam', interval.wraps)):
            if included:
                result[subset + '_gt'] += 1
                result[subset + '_tp'] += int(item['instance_id'] in found)
    return result, matches, predictions


def summary(c):
    ratio = lambda a, b: a / b if b else None
    return {'images': c['images'], 'door_gt': c['door_gt'], 'door_tp': c['door_tp'],
            'door_recall': ratio(c['door_tp'], c['door_gt']),
            'opening_gt': c['opening_gt'], 'opening_tp': c['opening_tp'],
            'opening_recall': ratio(c['opening_tp'], c['opening_gt']),
            'joint_recall': ratio(c['door_tp'] + c['opening_tp'], c['door_gt'] + c['opening_gt']),
            'candidates': c['candidates'], 'candidates_per_image': ratio(c['candidates'], c['images']),
            'unmatched_candidates': c['unmatched'],
            'unmatched_candidates_per_image': ratio(c['unmatched'], c['images']),
            'narrow_gt': c['narrow_gt'], 'narrow_tp': c['narrow_tp'],
            'narrow_recall': ratio(c['narrow_tp'], c['narrow_gt']),
            'seam_gt': c['seam_gt'], 'seam_tp': c['seam_tp'],
            'seam_recall': ratio(c['seam_tp'], c['seam_gt'])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=('calibration', 'evaluation'))
    p.add_argument('--labels', required=True)
    p.add_argument('--prediction-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--workpoints', help='required for evaluation')
    p.add_argument('--object-predictions', help='full model frozen-workpoint object export')
    args = p.parse_args()
    root = Path(args.prediction_dir)
    files = {m: root / (m + '.jsonl') for m in METHODS}
    labels = load(args.labels)
    pred = {m: load(path) for m, path in files.items()}
    if any(set(v) != set(labels) for v in pred.values()):
        raise ValueError('prediction identities differ from frozen labels')
    available = ('ok', 'no_candidates')
    common = sorted(uid for uid in labels if all(pred[m][uid]['status'] in available for m in METHODS))
    if not common:
        raise ValueError('no common successful predictions')
    coverage = {m: dict(Counter(row['status'] for row in pred[m].values())) for m in METHODS}
    weights = {m: sorted({r['checkpoint_sha256'] for r in rows.values() if r.get('checkpoint_sha256')})
               for m, rows in pred.items()}
    if any(len(weights[m]) != 1 for m in METHODS if m != 'C'):
        raise ValueError('each trained method must use exactly one checkpoint')
    output = Path(args.output)
    if output.exists():
        raise ValueError('refusing to overwrite frozen report')
    if args.phase == 'calibration':
        total = Counter()
        for uid in common:
            c, _, _ = counts(labels[uid], pred['C'][uid], 'C', None)
            total.update(c)
        budget = total['candidates'] / len(common)
        workpoints, scans = {}, {}
        for method in METHODS:
            if method == 'C':
                workpoints[method] = None
                continue
            scans[method] = []
            for threshold in THRESHOLDS:
                total = Counter()
                for uid in common:
                    c, _, _ = counts(labels[uid], pred[method][uid], method, threshold)
                    total.update(c)
                scans[method].append(dict(threshold=threshold, **summary(total)))
            feasible = [x for x in scans[method] if x['candidates_per_image'] <= budget + 1e-12]
            if feasible:
                chosen = max(feasible, key=lambda x: (x['joint_recall'] or 0., -x['candidates_per_image'], x['threshold']))
                status = 'within_budget'
            else:
                chosen = min(scans[method], key=lambda x: (abs(x['candidates_per_image'] - budget), -(x['joint_recall'] or 0.)))
                status = 'closest_no_feasible'
            workpoints[method] = {'threshold': chosen['threshold'], 'center_threshold': chosen['threshold'],
                                  'status': status, 'candidate_budget_difference': chosen['candidates_per_image'] - budget}
        report = {'schema_version': 'opening-fusion.workpoints.v1', 'phase': 'calibration',
                  'labels_sha256': content_hash(args.labels), 'prediction_sha256': {m: content_hash(f) for m, f in files.items()},
                  'checkpoint_sha256': weights, 'common_images': len(common), 'coverage': coverage,
                  'salve_candidate_budget': budget, 'selection': 'maximize joint raw GT recall at IoU 0.5 within SALVe average candidate budget',
                  'threshold_grid': list(THRESHOLDS), 'workpoints': workpoints, 'scans': scans}
    else:
        if not args.workpoints:
            raise ValueError('evaluation requires frozen calibration workpoints')
        frozen = json.load(open(args.workpoints))
        if frozen['checkpoint_sha256'] != weights:
            raise ValueError('evaluation checkpoints differ from calibration')
        results = {}
        for method in METHODS:
            results[method] = {}
            threshold = None if method == 'C' else frozen['workpoints'][method]['threshold']
            for iou in (.5, .7):
                total, per_image = Counter(), []
                for uid in common:
                    c, matches, found_candidates = counts(labels[uid], pred[method][uid], method, threshold, iou)
                    total.update(c)
                    per_image.append({'pano_id': uid, 'house_id': labels[uid]['house_id'], 'counts': dict(c),
                                      'matches': matches, 'candidates': found_candidates})
                results[method][str(iou)] = dict(summary(total), per_image=per_image)
        object_stats = None
        if args.object_predictions:
            objects = load(args.object_predictions)
            if set(objects) != set(labels):
                raise ValueError('object export identities differ')
            if {r.get('checkpoint_sha256') for r in objects.values()} != set(weights['full']):
                raise ValueError('object export uses a different full model checkpoint')
            object_stats = {'geometry_count_scope': 'all available evaluation images; refined interval metrics use the common set',
                            'statuses': dict(Counter(x['status'] for x in objects.values())),
                            'objects': sum(len(x.get('objects', [])) for x in objects.values()),
                            'valid_predicted_endpoint_geometry': sum(o['validity']['geometry'] for x in objects.values() for o in x.get('objects', [])),
                            'refined_boundaries': sum(o['boundary_status'] == 'applied_unverified' for x in objects.values() for o in x.get('objects', [])),
                            'refined_interval_metrics': {}}
            object_stats['geometry_valid_rate'] = (object_stats['valid_predicted_endpoint_geometry'] / object_stats['objects']
                                                   if object_stats['objects'] else None)
            for iou in (.5, .7):
                total, per = Counter(), []
                for uid in common:
                    row = objects[uid]
                    if row['status'] not in available:
                        continue
                    if row.get('threshold') != frozen['workpoints']['full']['threshold'] or row.get('center_threshold') != frozen['workpoints']['full']['center_threshold']:
                        raise ValueError('object workpoint differs from frozen candidate workpoint')
                    predictions = [dict(candidate_id=o['candidate_id'], category='unknown', **o['interval'])
                                   for o in row.get('objects', [])]
                    gt = [x for x in labels[uid]['instances'] if x['category'] in ('door', 'opening')]
                    matches = instance_assignment(gt, predictions, iou)
                    hits = {x['instance_id'] for x in matches}
                    c = Counter(images=1, candidates=len(predictions), unmatched=len(predictions)-len(matches))
                    for item in gt:
                        c[item['category'] + '_gt'] += 1
                        c[item['category'] + '_tp'] += int(item['instance_id'] in hits)
                        iv = CircularInterval.from_record(item)
                        for subset, included in (('narrow', iv.width * 360 < 5.625), ('seam', iv.wraps)):
                            if included:
                                c[subset + '_gt'] += 1
                                c[subset + '_tp'] += int(item['instance_id'] in hits)
                    total.update(c)
                    per.append({'pano_id': uid, 'house_id': labels[uid]['house_id'], 'matches': matches, 'counts': dict(c)})
                object_stats['refined_interval_metrics'][str(iou)] = dict(summary(total), per_image=per)
        report = {'schema_version': 'opening-fusion.evaluation.v1', 'phase': 'evaluation',
                  'labels_sha256': content_hash(args.labels), 'workpoints_sha256': content_hash(args.workpoints),
                  'prediction_sha256': {m: content_hash(f) for m, f in files.items()},
                  'checkpoint_sha256': weights, 'requested_images': len(labels), 'common_images': len(common),
                  'houses': len({labels[x]['house_id'] for x in common}), 'coverage': coverage,
                  'object_stats': object_stats, 'results': results,
                  'limitations': ['ZInD projected labels are unreviewed and may omit targets; unmatched is not verified false positive',
                                  'backbone and SALVe training-house exposure unknown',
                                  'SALVe has no native confidence; it is a fixed operating point',
                                  'legacy detector already uses geometry; this is not a no-geometry comparison',
                                  'descriptors use single-image supervision and cross-view performance is unverified']}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output, report)
    print(json.dumps({'phase': args.phase, 'common_images': len(common), 'coverage': coverage}))


if __name__ == '__main__':
    main()
