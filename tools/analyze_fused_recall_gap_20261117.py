#!/usr/bin/env python
"""Retrospective matched-instance diagnosis; never selects a test workpoint."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from portallayout.opening_benchmark.adapters import probability_candidates
from portallayout.opening_benchmark.circular import CircularInterval, circular_iou
from portallayout.opening_benchmark.metrics import instance_assignment
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


def read_rows(path):
    with Path(path).open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    result = {x['pano_id']: x for x in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate panorama identity: ' + str(path))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--report', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--full-predictions', required=True)
    p.add_argument('--workpoints', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--bootstrap', type=int, default=2000)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError('refusing to overwrite an existing analysis')
    report = json.load(open(args.report))
    workpoints = json.load(open(args.workpoints))
    if content_hash(args.labels) != report['labels_sha256']:
        raise ValueError('labels differ from evaluation')
    if content_hash(args.workpoints) != report['workpoints_sha256']:
        raise ValueError('workpoint differs from evaluation')
    if content_hash(args.full_predictions) != report['prediction_sha256']['full']:
        raise ValueError('full predictions differ from evaluation')
    labels, raw = read_rows(args.labels), read_rows(args.full_predictions)
    methods = ('A_initial', 'full', 'C')
    per = {m: {x['pano_id']: x for x in report['results'][m]['0.5']['per_image']} for m in methods}
    ids = set(per['full'])
    if not ids or not ids <= labels.keys() or not ids <= raw.keys() or any(set(per[m]) != ids for m in methods):
        raise ValueError('common image identities differ')
    if args.bootstrap < 1:
        raise ValueError('bootstrap count must be positive')
    threshold = workpoints['workpoints']['full']['threshold']
    categories = defaultdict(Counter)
    widths = defaultdict(Counter)
    old_only_overlap = Counter()
    old_only_width = Counter()
    sources = Counter()
    centers = Counter()
    by_house = defaultdict(Counter)
    for uid in sorted(ids):
        label, row = labels[uid], raw[uid]
        if row['status'] not in ('ok', 'no_candidates'):
            raise ValueError('failed prediction appeared in common set')
        gt = [x for x in label['instances'] if x.get('category') in ('door', 'opening')]
        if len({x['instance_id'] for x in gt}) != len(gt):
            raise ValueError('duplicate ground-truth instance')
        matches = {m: {x['instance_id'] for x in per[m][uid]['matches']} for m in methods}
        final_candidates = per['full'][uid]['candidates']
        source_by_id = {x['candidate_id']: x.get('candidate_source', 'unknown') for x in final_candidates}
        sources.update(source_by_id.values())
        centers['matched_center_candidates'] += sum(source_by_id[x['candidate_id']] == 'center_width'
                                                    for x in per['full'][uid]['matches'])
        # Rebuild dense-only candidates from probabilities, rather than removing
        # centers after NMS: a center might already have suppressed a dense item.
        dense_only, _ = probability_candidates(row['probability'], threshold, min_width=1)
        dense_hits = {x['instance_id'] for x in instance_assignment(gt, dense_only, .5)}
        centers['joint_full_hits'] += len(matches['full'])
        centers['dense_only_hits'] += len(dense_hits)
        centers['full_hit_dense_missed'] += len(matches['full'] - dense_hits)
        centers['dense_hit_full_missed'] += len(dense_hits - matches['full'])
        for item in gt:
            ident, category = item['instance_id'], item['category']
            a, b, c = (ident in matches[m] for m in methods)
            categories[category]['both' if a and b else 'old_only' if a else 'full_only' if b else 'neither'] += 1
            interval = CircularInterval.from_record(item)
            degrees = interval.width * 360
            band = '<5.625' if degrees < 5.625 else '5.625-15' if degrees < 15 else '15-30' if degrees < 30 else '>=30'
            widths[band].update({'gt': 1, 'old_hits': int(a), 'full_hits': int(b), 'salve_hits': int(c)})
            house = by_house[label['house_id']]
            house.update({category + '_gt': 1, category + '_old': int(a),
                          category + '_full': int(b), category + '_salve': int(c)})
            if a and not b:
                old_only_width['old_only_ge30' if degrees >= 30 else 'old_only_lt30'] += 1
                ranked = sorted(((circular_iou(interval, CircularInterval.from_record(x)),
                                  CircularInterval.from_record(x).width) for x in final_candidates), reverse=True)
                overlap, width = ranked[0] if ranked else (0., 0.)
                category_name = ('no_overlap' if overlap <= 1e-12 else 'iou_0_to_0.3' if overlap < .3
                                 else 'iou_0.3_to_0.5' if overlap < .5 else 'iou_ge_0.5_assignment')
                old_only_overlap[category + '__' + category_name] += 1
                if overlap > 1e-12:
                    ratio = width / interval.width
                    bucket = ('best_width_lt_half' if ratio < .5 else 'best_width_half_to_equal' if ratio < 1
                              else 'best_width_1_to_2x' if ratio < 2 else 'best_width_ge_2x')
                    old_only_width[bucket] += 1
                    if degrees >= 30:
                        old_only_width['ge30_' + bucket] += 1
            elif b and not a:
                old_only_width['full_only_ge30' if degrees >= 30 else 'full_only_lt30'] += 1
    houses = sorted(by_house)
    rng = np.random.default_rng(args.seed)
    sample = rng.integers(0, len(houses), size=(args.bootstrap, len(houses)))
    intervals = {}
    for category in ('door', 'opening', 'joint'):
        def values(method):
            if category == 'joint':
                return np.array([by_house[h]['door_' + method] + by_house[h]['opening_' + method] for h in houses], dtype=float)
            return np.array([by_house[h][category + '_' + method] for h in houses], dtype=float)
        denominator = values('gt')[sample].sum(axis=1)
        for other in ('old', 'salve'):
            difference = values('full')[sample].sum(axis=1) - values(other)[sample].sum(axis=1)
            valid = denominator > 0
            bootstrap = difference[valid] / denominator[valid]
            point = (values('full').sum() - values(other).sum()) / values('gt').sum()
            intervals[category + '_full_minus_' + other] = {
                'point_percentage_points': float(point * 100),
                'bootstrap_95_percentage_points': [float(x * 100) for x in np.percentile(bootstrap, [2.5, 97.5])],
                'usable_resamples': int(valid.sum())}
    result = {'schema_version': 'opening-fusion.retrospective-gap.v1',
              'role': 'posthoc diagnostic; not for test-set parameter selection',
              'image_count': len(ids), 'house_count': len(houses),
              'source_sha256': {name: content_hash(path) for name, path in
                                [('report', args.report), ('labels', args.labels),
                                 ('full_predictions', args.full_predictions), ('workpoints', args.workpoints),
                                 ('analysis_code', __file__)]},
              'workpoints': {'old': workpoints['workpoints']['A_initial'], 'full': workpoints['workpoints']['full'],
                             'salve_budget_per_image': workpoints['salve_candidate_budget']},
              'paired_instance_hits': {k: dict(v) for k, v in categories.items()},
              'gt_width_degrees': {k: dict(v) for k, v in widths.items()},
              'old_only_best_full_iou': dict(old_only_overlap),
              'old_only_best_candidate_width': dict(old_only_width),
              'full_candidate_sources': dict(sources), 'center_branch_counterfactual': dict(centers),
              'paired_house_bootstrap': {'seed': args.seed, 'resamples': args.bootstrap,
                                         'difference': 'full minus other', 'intervals': intervals},
              'limitations': ['raw ZInD labels are unreviewed and may omit instances',
                              'the evaluation images were already inspected for follow-up design',
                              'historical model pretraining exposure is unknown',
                              'bootstrap conditions on these checkpoints and does not account for training randomness',
                              'source models differ in objectives, augmentation and optimization']}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output, result)
    print(json.dumps({'output': str(output), 'paired_instance_hits': result['paired_instance_hits'],
                      'center_branch_counterfactual': result['center_branch_counterfactual'],
                      'paired_house_bootstrap': result['paired_house_bootstrap']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
