"""Select the existing strict opening workpoint on reviewed calibration houses."""
import argparse
from pathlib import Path

from portallayout.engine.floor_calibration import strict_opening_workpoint
from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.opening_benchmark.metrics import evaluate_pairs
from portallayout.opening_benchmark.pair_labels import assignment_targets
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


def calibrate(protocol, pairs, views, predictions, decisions):
    if 'audit' in protocol and 'test_candidate' not in protocol:
        protocol = dict(protocol, test_candidate=protocol['audit'])
    roles = [set(protocol[k]) for k in ('fit','selection','calibration','test_candidate')]
    if any(a & b for i,a in enumerate(roles) for b in roles[i+1:]):
        raise ValueError('house roles overlap')
    if any(r['house_id'] not in roles[2] for r in pairs + views):
        raise ValueError('only reviewed calibration houses may select a threshold')
    rows = {r['pair_id']:r for r in pairs}
    if {r['pair_id'] for r in decisions} != set(rows) or any(r.get('threshold') != 0 for r in decisions):
        raise ValueError('calibration requires complete pre-threshold prediction exports')
    stats = evaluate_pairs(pairs, views, predictions, decisions, ('door','opening'))
    labels = {v['pano_id']:v for v in views}
    pred = {v['pano_id']:v for v in predictions}
    chosen = {d['pair_id']:d for d in decisions}
    image_ids = {r['pano_id'] for r in views}
    if set(pred) != image_ids:
        raise ValueError('calibration view and prediction identities differ')
    models = {r.get('checkpoint_sha256') for r in decisions}
    decoders = {r.get('workpoints_sha256') for r in predictions}
    if len(models)>1 or len(decoders)>1:
        raise ValueError('mixed matcher or detector workpoints in calibration')
    records = []
    for result in stats['per_pair']:
        if not result['eligible'] or result['decision'] in ('unreported','inference_failed'):
            continue
        p = rows[result['pair_id']]
        a,b = p['pano_a'],p['pano_b']
        ta,_ = assignment_targets(p, labels[a], labels[b], pred[a], pred[b])
        matches = []
        if result['decision'] == 'accepted':
            target = int(result['correct'])
            if result['status'] in ('indeterminate_selected','other_closed_door','other_valid_category'):
                target = -1
            matches.append(dict(confidence=chosen[p['pair_id']]['confidence'], target=target))
        records.append(dict(role='calibration', house_id=p['house_id'], matches=matches,
            numerical_status='no_candidates' if result['decision']=='no_candidates' else 'assigned',
            relationship='cross_room' if p['relation_scope']=='cross_complete_room' else 'other',
            positive_cells=sum(x>=0 for x in ta), known_negative_pair=p['label']=='negative'))
    return dict(workpoint=strict_opening_workpoint(records), manifest_pairs=len(pairs), scored_pairs=len(records),
                status_counts=stats['status_counts'], target='reviewed_open_doors_and_openings',
                decision_scope='one_mutual_top1_per_pair', matcher_sha256=next(iter(models), None),
                source_method=stats['source_method'], detector_workpoints_sha256=next(iter(decoders),None),
                calibration_houses=sorted(roles[2]), audit_houses=sorted(roles[3]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('protocol','pairs','labels','predictions','decisions','output'):
        p.add_argument('--'+key, required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('use a new calibration output')
    report = calibrate(read_json(a.protocol), *[read_jsonl(path) for path in
                       (a.pairs,a.labels,a.predictions,a.decisions)])
    report['inputs_sha256'] = {k:content_hash(v) for k,v in vars(a).items() if k!='output'}
    write_json_atomic(a.output,report)
