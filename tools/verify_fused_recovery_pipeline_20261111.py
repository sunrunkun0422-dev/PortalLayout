#!/usr/bin/env python
"""Freeze the memory-bounded continuation and reuse completed controls."""
import json
from pathlib import Path

import torch

from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic


def read(path):
    with path.open() as f:
        return json.load(f)


def main():
    root = Path('outputs/opening_recall_comparison_20261108/fused_A_20261111_recovery')
    previous = Path('outputs/opening_recall_comparison_20261108/fused_A_20261110_cpu')
    original = Path('outputs/opening_recall_comparison_20261108/fused_A_20261110')
    prior = Path('outputs/opening_recall_comparison_20261108/opening_A_full_training_20261110')
    result_path = root / 'preflight/result.json'
    result = read(result_path)
    if (result['source_epoch'] != 2 or result['recovered_epoch'] != 2 or
            result['source_workers'] != 12 or result['recovered_workers'] != 8 or
            result['recovered_prefetch'] != 1 or result['max_parameter_difference'] >= 1e-5):
        raise ValueError('loader migration preflight failed')
    visual = root / 'train_visual'
    lineage = read(visual / 'lineage.json')
    contract = read(visual / 'contract.json')
    if (lineage['new_contract_fingerprint'] != fingerprint(contract) or
            contract['settings']['workers'] != 8 or contract['settings']['cpu_threads'] != 12 or
            contract['settings']['prefetch_factor'] != 1 or contract['settings']['device'] != 'cuda:0'):
        raise ValueError('visual continuation contract is inconsistent')
    for name in ('last', 'best'):
        if content_hash(previous / ('train_visual/' + name + '.pt')) != lineage['source_' + name + '_sha256']:
            raise ValueError('original visual checkpoint changed')
    completed = {}
    for mode in ('full', 'legacy'):
        directory = previous / ('train_' + mode)
        report = read(directory / 'training_report.json')
        if report['status'] not in ('complete', 'early_stopped'):
            raise ValueError(mode + ' is not completed')
        checkpoint = torch.load(directory / 'best.pt', map_location='cpu')
        if checkpoint['mode'] != mode or checkpoint['contract']['settings']['device'] != 'cuda:0':
            raise ValueError(mode + ' checkpoint identity mismatch')
        completed[mode] = {'best_checkpoint_sha256': content_hash(directory / 'best.pt'),
                           'training_report_sha256': content_hash(directory / 'training_report.json')}
    split = original / 'frozen_splits/manifest.json'
    for name, checksum in read(split)['outputs_sha256'].items():
        if content_hash(split.parent / name) != checksum:
            raise ValueError('frozen split changed: ' + name)
    files = ['tools/run_fused_opening_recovery_20261111.sh', __file__,
             'tools/migrate_fused_loader_checkpoint_20261111.py',
             'tools/train_fused_openings_cpu_20261110.py', 'tools/train_fused_openings_recovery_20261111.py',
             'tools/predict_fused_openings_20261110.py', 'tools/evaluate_fused_openings_20261110.py',
             'tools/cache_raw_opening_features_20261110.py', 'tools/cache_fused_opening_features_20261110.py',
             'portallayout/opening_benchmark/fused_model.py', 'portallayout/opening_benchmark/fused_training.py',
             'portallayout/opening_benchmark/fused_inference.py', 'portallayout/opening_benchmark/model.py',
             'portallayout/opening_benchmark/data.py', 'portallayout/opening_benchmark/circular.py',
             'portallayout/opening_benchmark/adapters.py', 'portallayout/opening_benchmark/metrics.py',
             'portallayout/models/cross_scene_matcher.py', 'portallayout/models/opening_representation.py']
    freeze = {'schema_version': 'opening-fusion.recovery-pipeline.v1',
              'code_sha256': {p: content_hash(p) for p in files},
              'previous_pipeline_contract_sha256': content_hash(previous / 'pipeline_contract.json'),
              'train_labels_sha256': content_hash(prior / 'fit.labels.jsonl'),
              'selection_labels_sha256': content_hash(prior / 'selection.labels.jsonl'),
              'one_d_index_sha256': content_hash(prior / 'cache/index.json'),
              'two_d_index_sha256': content_hash(original / 'cache2d/index.json'),
              'frozen_splits_sha256': content_hash(split), 'lineage_sha256': content_hash(visual / 'lineage.json'),
              'preflight_sha256': content_hash(result_path), 'completed_models': completed,
              'resume_visual_from_epoch': lineage['completed_epoch'],
              'settings': {'device': 'cuda:0', 'workers': 8, 'cpu_threads': 12, 'prefetch_factor': 1,
                           'batch_size': 16, 'seed': 123, 'lr': .0003, 'epochs': 20,
                           'min_epochs': 10, 'patience': 3},
              'reason': 'memory pressure terminated 12-worker job; preserve all trained state',
              'model_data_optimizer_and_loss_unchanged': True}
    path = root / 'pipeline_contract.json'
    if path.exists():
        if read(path) != freeze:
            raise ValueError('recovery pipeline contract changed')
    else:
        write_json_atomic(path, freeze)
    print(json.dumps({'pipeline_contract': str(path), 'resume_visual_from_epoch': lineage['completed_epoch'],
                      'device': 'cuda:0', 'workers': 8, 'cpu_threads': 12, 'prefetch_factor': 1}))


if __name__ == '__main__':
    main()
