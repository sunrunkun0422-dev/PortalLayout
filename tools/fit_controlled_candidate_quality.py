"""Fit an optional pre-NMS rank calibration bound to one detector and frozen workpoint."""
import argparse
from pathlib import Path
from portallayout.opening_benchmark.candidate_quality import fit_quality
from portallayout.opening_benchmark.controlled_v2 import controlled_candidates
from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('labels','predictions','workpoints','protocol','output'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--budget', choices=('equal_C','high_recall'), required=True)
    a = p.parse_args()
    labels, dense = read_jsonl(a.labels), read_jsonl(a.predictions)
    protocol, wp = read_json(a.protocol), read_json(a.workpoints)
    fit = set(protocol['fit'])
    if 'audit' in protocol and 'test_candidate' not in protocol:
        protocol = dict(protocol, test_candidate=protocol['audit'])
    if any(fit & set(protocol[k]) for k in ('selection','calibration','test_candidate')):
        raise ValueError('fit houses overlap another role')
    ids = {r['pano_id'] for r in labels}
    if (len(ids)!=len(labels) or len(ids)!=len(dense) or ids!={r['pano_id'] for r in dense}
            or any(r['house_id'] not in fit for r in labels)):
        raise ValueError('fit houses or prediction identities differ')
    selected = wp['workpoints'][a.budget]
    if selected['status']!='selected' or a.output.exists():
        raise ValueError('requires selected workpoint and new output')
    thresholds = {k:selected[k] for k in ('dense_threshold','center_threshold','nms_iou')}
    proposals = {}
    for row in dense:
        if row.get('checkpoint_sha256') != wp['checkpoint_sha256']:
            raise ValueError('checkpoint differs from workpoint')
        if row['status']=='ok':
            proposals[row['pano_id']] = controlled_candidates(row['probability'],row['center_probability'],
                row['width'],row['offset'],**thresholds)['before_dedup']
    branches = fit_quality(labels,proposals)
    required = {b for b,k in [('dense_component','dense_threshold'),('center_width','center_threshold')]
                if thresholds[k] is not None}
    if set(branches) != required:
        raise ValueError('insufficient fit support for enabled proposal branches')
    write_json_atomic(a.output,dict(schema='controlled-candidate-quality.v1',budget=a.budget,
        workpoints_sha256=content_hash(a.workpoints),checkpoint_sha256=wp['checkpoint_sha256'],
        labels_sha256=content_hash(a.labels),predictions_sha256=content_hash(a.predictions),
        protocol_sha256=content_hash(a.protocol),fit_houses=sorted({r['house_id'] for r in labels}),branches=branches))
