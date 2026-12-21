"""Review-aware development evaluation of the frozen pair study, including optional GT intervals."""
import argparse
from pathlib import Path

from portallayout.opening_benchmark.adapters import prediction_record
from portallayout.opening_benchmark.circular import CircularInterval
from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.opening_benchmark.matcher import match_external_pairs
from portallayout.opening_benchmark.metrics import evaluate_pairs, summarize_images, unresolved_target
from portallayout.opening_benchmark.semantics import target_instance
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


def oracle_predictions(labels):
    rows = []
    for view in labels:
        base = (view['pano_id'], view['house_id'], view['floor_id'], 'reviewed_interval_oracle')
        if view['annotation_complete'] != 'confirmed' or any(unresolved_target(x) for x in view['instances']):
            rows.append(prediction_record(*base, 'prediction_missing', reason='inventory_incomplete'))
            continue
        candidates = [dict(candidate_id=x['instance_id'], category=x['category'], score=None,
                           **CircularInterval.from_record(x).as_dict()) for x in view['instances'] if target_instance(x)]
        rows.append(prediction_record(*base, 'ok' if candidates else 'no_candidates', candidates))
    return rows


def evaluate(args):
    labels, annotations = read_jsonl(args.labels), read_jsonl(args.pair_labels)
    public = read_jsonl(args.pairs)
    manifest = {p['pair_id']: p for p in public}
    if (len(manifest) != len(public) or {r['pair_id'] for r in annotations} != set(manifest) or
            any(any(r[k] != manifest[r['pair_id']][k] for k in ('pano_a','pano_b','house_id','floor_id')) for r in annotations)):
        raise ValueError('reviewed pair manifest differs from public inference manifest')
    summary = read_json(args.run/'summary.json')
    if summary['pairs_sha256'] != content_hash(args.pairs):
        raise ValueError('frozen inference pair manifest changed')
    if args.calibration and args.oracle:
        raise ValueError('reviewed-interval oracle is a separate diagnostic')
    calibration = read_json(args.calibration) if args.calibration else None
    if calibration is not None:
        if (calibration['workpoint']['status'] != 'calibrated' or
                calibration['matcher_sha256'] != summary['matcher_sha256'] or
                calibration['source_method'] not in summary['methods'] or
                any(p['house_id'] not in calibration['audit_houses'] for p in public)):
            raise ValueError('audit requires the frozen calibrated matcher and disjoint audit houses')
    required = {r[k] for r in public for k in ('pano_a','pano_b')}
    if {v['pano_id'] for v in labels} != required:
        raise ValueError('view labels differ from frozen study')
    methods = {name: (read_jsonl(args.run/(name+'.predictions.jsonl')), read_jsonl(args.run/(name+'.decisions.jsonl')))
               for name in summary['methods']}
    if calibration is not None:
        method = calibration['source_method']
        pred, decisions = methods[method]
        if any(p.get('workpoints_sha256') != calibration['detector_workpoints_sha256'] for p in pred):
            raise ValueError('calibrated frontend differs from audit')
        threshold = calibration['workpoint']['threshold']
        decisions = [dict(d, status='no_match') if d['status']=='accepted' and d['confidence'] < threshold
                     else d for d in decisions]
        methods = {method:(pred,decisions)}
    available = {'ok','no_candidates'}
    common = set.intersection(*[{r['pano_id'] for r in preds if r['status'] in available} for preds, _ in methods.values()])
    common_pairs = [p for p in annotations if p['pano_a'] in common and p['pano_b'] in common]
    common_labels = [v for v in labels if v['pano_id'] in common]
    output = {'role':'development_only', 'run_sha256':content_hash(args.run/'summary.json'),
              'pair_labels_sha256':content_hash(args.pair_labels), 'labels_sha256':content_hash(args.labels),
              'all_pairs':len(public), 'common_pairs':len(common_pairs), 'common_images':len(common),
              'confirmed_pairs':sum(p['review_status']=='confirmed' for p in annotations), 'methods':{}}
    if calibration is not None:
        output.update(role='frozen_workpoint_audit', calibration_sha256=content_hash(args.calibration))
    if args.oracle:
        if not args.cache or not args.matcher or content_hash(args.matcher) != summary['matcher_sha256']:
            raise ValueError('oracle requires the same feature cache and matcher')
        if content_hash(args.cache/'index.json') != summary['cache_index_sha256']:
            raise ValueError('oracle cache differs')
        pred = oracle_predictions(labels)
        aux = read_jsonl(args.run/'auxiliary.jsonl')
        if any(x['checkpoint_sha256'] != summary['auxiliary_sha256'] for x in aux):
            raise ValueError('oracle auxiliary checkpoint differs')
        decisions = match_external_pairs(public, pred, aux, read_json(args.cache/'index.json'), args.cache,
                                         args.matcher, 0., args.device, diagnostic_allow_unverified=True,
                                         report_rankings=True)
        methods['reviewed_interval_oracle'] = pred, decisions
    for method, (pred, decisions) in methods.items():
        if {x['pair_id'] for x in decisions} != set(manifest) or {x['pano_id'] for x in pred} != required:
            raise ValueError('incomplete frozen export')
        results = {}
        for iou in (.5,.7):
            single = summarize_images(common_labels, pred, threshold=iou)
            full = evaluate_pairs(annotations, labels, pred, decisions, ('door','opening'), iou)
            paired = evaluate_pairs(common_pairs, labels, pred, decisions, ('door','opening'), iou)
            ranking = {}
            for key in ('cosine','width_ratio','matcher'):
                forced = []
                for d in decisions:
                    top = d.get('forced_rankings',{}).get(key)
                    if top is not None:
                        forced.append(dict(pair_id=d['pair_id'], status='accepted', **top))
                    else:
                        forced.append(dict(pair_id=d['pair_id'], status='no_candidates' if d['status']=='no_candidates' else 'unreported'))
                stats = evaluate_pairs(common_pairs, labels, pred, forced, ('door','opening'), iou)
                ranking[key] = dict(conditional_top1=stats['conditional_top1'], status_counts=stats['status_counts'],
                                    by_scope=stats['per_scope'])
            results[str(iou)] = dict(single_image_common={k:v for k,v in single.items() if k!='per_image'},
                all_pairs=full, common_pairs=paired, forced_rankings_common=ranking)
        output['methods'][method] = results
    if args.output.exists():
        raise ValueError('use a new evaluation output')
    write_json_atomic(args.output, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('labels','pair-labels','pairs','run','output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--calibration', type=Path, help='apply one frozen method-specific calibration on its audit houses')
    parser.add_argument('--oracle', action='store_true')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--matcher', type=Path)
    parser.add_argument('--device', default='cpu')
    evaluate(parser.parse_args())
