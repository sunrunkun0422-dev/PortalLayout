#!/usr/bin/env python
"""Freeze the CPU-parallel pipeline without modifying the original run."""
import json
from pathlib import Path

import torch

from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


def main():
    root = Path('outputs/opening_recall_comparison_20261108/fused_A_20261110_cpu')
    original = Path('outputs/opening_recall_comparison_20261108/fused_A_20261110')
    prior = Path('outputs/opening_recall_comparison_20261108/opening_A_full_training_20261110')
    preflight = root / 'preflight'
    result = json.loads((preflight / 'result.json').read_text())
    contract = json.loads((preflight / 'resume/contract.json').read_text())
    report = json.loads((preflight / 'resume/training_report.json').read_text())
    if (result['resume_epoch'] != 2 or result['max_parameter_difference'] >= 1e-5 or
            contract['settings']['batch_size'] != 16 or contract['settings']['workers'] != 12 or
            contract['settings']['cpu_threads'] != 12 or contract['mode'] != 'full' or
            report['status'] != 'complete'):
        raise ValueError('full-model batch-16 GPU resume preflight did not pass')
    for file, checksum in contract['code_sha256'].items():
        if content_hash(file) != checksum:
            raise ValueError('preflight was run with different training code: ' + file)
    if contract['initial_head_sha256'] != content_hash(prior / 'train/best.pt'):
        raise ValueError('preflight used a different initialization')
    original_preflight = original / 'preflight/batch16'
    inputs = [json.loads(x) for x in (original_preflight / 'inputs.jsonl').read_text().splitlines()]
    predictions = [json.loads(x) for x in (original_preflight / 'predictions_v2.jsonl').read_text().splitlines()]
    if len(inputs) != len(predictions) or any(x['status'] not in ('ok', 'no_candidates') for x in predictions):
        raise ValueError('real-image object inference preflight failed')
    if not any(x.get('objects') for x in predictions):
        raise ValueError('object preflight exported no objects')
    split_path = original / 'frozen_splits/manifest.json'
    split = json.loads(split_path.read_text())
    for name, checksum in split['outputs_sha256'].items():
        if content_hash(split_path.parent / name) != checksum:
            raise ValueError('frozen split has changed')
    code = ['tools/run_fused_opening_pipeline_cpu_20261110.sh', __file__,
            'tools/cache_fused_opening_features_20261110.py', 'tools/cache_raw_opening_features_20261110.py',
            'tools/train_fused_openings_cpu_20261110.py', 'tools/predict_fused_openings_20261110.py',
            'tools/evaluate_fused_openings_20261110.py', 'portallayout/opening_benchmark/fused_model.py',
            'portallayout/opening_benchmark/fused_training.py', 'portallayout/opening_benchmark/fused_inference.py',
            'portallayout/opening_benchmark/data.py', 'portallayout/opening_benchmark/model.py',
            'portallayout/opening_benchmark/adapters.py', 'portallayout/opening_benchmark/circular.py',
            'portallayout/opening_benchmark/metrics.py', 'portallayout/models/cross_scene_matcher.py',
            'portallayout/models/opening_representation.py']
    freeze = {'schema_version': 'opening-fusion.pipeline.v1', 'code_sha256': {x: content_hash(x) for x in code},
              'fit_labels_sha256': content_hash(prior / 'fit.labels.jsonl'),
              'selection_labels_sha256': content_hash(prior / 'selection.labels.jsonl'),
              'one_d_index_sha256': content_hash(prior / 'cache/index.json'),
              'spatial_cache_contract_sha256': content_hash(original / 'cache2d/contract.json'),
              'spatial_cache_index_sha256': content_hash(original / 'cache2d/index.json'),
              'original_pipeline_contract_sha256': content_hash(original / 'pipeline_contract.json'),
              'cpu_benchmark_sha256': content_hash(original / 'cpu_loader_benchmark.json'),
              'initial_head_sha256': content_hash(prior / 'train/best.pt'),
              'frozen_split_sha256': content_hash(split_path), 'preflight_sha256': content_hash(preflight / 'result.json'),
              'pytorch': torch.__version__, 'seed': 123, 'batch_size': 16, 'workers': 12, 'cpu_threads': 12,
              'optimizer': 'Adam', 'lr': .0003,
              'epochs_max': 20, 'epochs_min': 10, 'early_stop_patience': 3,
              'models': ['full', 'legacy', 'visual', 'visual_structure', 'visual_structure_geometry'],
              'target': 'raw_zind_door_opening_unreviewed', 'no_cross_view_supervision': True,
              'pretraining_exposure': 'unknown'}
    path = root / 'pipeline_contract.json'
    if path.exists():
        if json.loads(path.read_text()) != freeze:
            raise ValueError('pipeline contract changed; do not resume with modified inputs or code')
    else:
        write_json_atomic(path, freeze)
    print(json.dumps({'pipeline_contract': str(path), 'preflight': result,
                      'train_images': 54033, 'selection_images': 500}))


if __name__ == '__main__':
    main()
