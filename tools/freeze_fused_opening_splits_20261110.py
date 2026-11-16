#!/usr/bin/env python
"""Freeze house-separated calibration/evaluation views before prediction."""
import hashlib
import json
from pathlib import Path

from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.opening_benchmark.data import public_input, stable_order
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic
from tools.opening_benchmark import get_house_labels


def main():
    protocol_path = Path('experiments/opening_recall_comparison_20261108/protocol_conservative.json')
    protocol = json.loads(protocol_path.read_text())
    output = Path('outputs/opening_recall_comparison_20261108/fused_A_20261110/frozen_splits')
    manifest = output / 'manifest.json'
    if manifest.exists():
        existing = json.loads(manifest.read_text())
        if existing['protocol_sha256'] != content_hash(protocol_path):
            raise ValueError('house protocol changed')
        for file, checksum in existing['outputs_sha256'].items():
            if content_hash(output / file) != checksum:
                raise ValueError('frozen split artifact changed: ' + file)
        print('verified existing frozen splits')
        return
    if output.exists() and any(output.iterdir()):
        raise ValueError('incomplete frozen split directory; do not overwrite')
    output.mkdir(parents=True, exist_ok=True)
    houses = sorted(protocol['calibration'], key=lambda x: (stable_order(123, 'fusion-house:' + str(x)), str(x)))
    groups = {'calibration': houses[:40], 'evaluation': houses[40:]}
    if len(houses) != 79 or set(groups['calibration']) & set(groups['evaluation']):
        raise ValueError('unexpected or overlapping held-out house protocol')
    raw = '/home/feixia/pythonProject/AAAsrk/zind/data'
    salve = Path('/home/feixia/pythonProject/AAAsrk/salve/data/ZInD_HorizonNet_predictions/horizon_net')
    details, output_hashes = {}, {}
    for group, selected_houses in groups.items():
        labels, missing_houses, source_hashes = get_house_labels(raw, selected_houses)
        eligible, excluded = [], {'source_issues': 0, 'missing_image': 0, 'missing_salve': 0}
        for label in labels:
            if label.get('source_issues'):
                excluded['source_issues'] += 1
                continue
            if not safe_path(raw, label['image_relative_path']).is_file():
                excluded['missing_image'] += 1
                continue
            if not (salve / label['house_id'] / (Path(label['pano_id']).stem + '.json')).is_file():
                excluded['missing_salve'] += 1
                continue
            key = hashlib.sha256(('123\0fusion-' + group + '\0' + label['pano_id']).encode()).hexdigest()
            eligible.append((key, label['pano_id'], label))
        eligible.sort(key=lambda x: (x[0], x[1]))
        selected = [x[2] for x in eligible[:500]]
        if len(selected) != 500 or len({x['pano_id'] for x in selected}) != 500:
            raise ValueError('not enough unique eligible views for ' + group)
        for suffix, rows in (('labels.raw.jsonl', selected), ('inputs.jsonl', map(public_input, selected))):
            name = group + '.' + suffix
            with (output / name).open('x') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
            output_hashes[name] = content_hash(output / name)
        details[group] = {'house_ids': selected_houses, 'missing_houses': missing_houses,
                          'eligible_images': len(eligible), 'selected_images': len(selected),
                          'selected_houses': len({x['house_id'] for x in selected}),
                          'excluded': excluded, 'annotation_hashes': source_hashes}
    report = {'schema_version': 'opening-fusion.frozen-splits.v1', 'seed': 123,
              'protocol_sha256': content_hash(protocol_path), 'outputs_sha256': output_hashes,
              'sampling': 'SHA256 seed 123 and house/pano identity; valid projection and image/SALVe filename presence only; no predictions',
              'labels': 'raw ZInD door and opening; unreviewed; door state ignored',
              'exposure': 'historical backbone and SALVe pretraining exposure unknown', 'groups': details}
    write_json_atomic(manifest, report)
    print(json.dumps({k: {'images': v['selected_images'], 'houses': v['selected_houses'],
                           'eligible': v['eligible_images']} for k, v in details.items()}))


if __name__ == '__main__':
    main()
