#!/usr/bin/env python
"""Move an epoch checkpoint to a new, explicitly recorded loader contract."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic


OLD_TRAINER = 'tools/train_fused_openings_cpu_20261110.py'
NEW_TRAINER = 'tools/train_fused_openings_recovery_20261111.py'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError('workers must be positive')
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('refusing to overwrite an existing training directory')
    with (source / 'contract.json').open() as f:
        old_contract = json.load(f)
    with (source / 'training_report.json').open() as f:
        report = json.load(f)
    old_hash = fingerprint(old_contract)
    last = torch.load(source / 'last.pt', map_location='cpu')
    best = torch.load(source / 'best.pt', map_location='cpu')
    for name, value in [('last', last), ('best', best)]:
        if (value.get('schema_version') != 'opening-fusion.checkpoint.v1' or
                value.get('contract') != old_contract or value.get('contract_fingerprint') != old_hash):
            raise ValueError(name + ' checkpoint contract is invalid')
        if not all(k in value for k in ('state_dict', 'optimizer', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng')):
            raise ValueError(name + ' checkpoint lacks required training state')
    if old_contract['code_sha256'].get(OLD_TRAINER) != content_hash(OLD_TRAINER):
        raise ValueError('source trainer changed')
    for path, checksum in old_contract['code_sha256'].items():
        if content_hash(path) != checksum:
            raise ValueError('original training code changed: ' + path)
    if (report.get('epoch') != last['epoch'] or report.get('contract_fingerprint') != old_hash or
            len(last['history']) != last['epoch'] or report.get('history') != last['history'] or
            best['best'] != last['best'] or last['mode'] != old_contract['mode'] or best['mode'] != last['mode']):
        raise ValueError('source report, history or best checkpoint is inconsistent')
    if [x['epoch'] for x in last['history']] != list(range(1, last['epoch'] + 1)):
        raise ValueError('source epoch history is not continuous')
    if not 0 < last['epoch'] < old_contract['settings']['epochs']:
        raise ValueError('source checkpoint has no unfinished training epochs')
    new_contract = copy.deepcopy(old_contract)
    new_contract['settings']['workers'] = args.workers
    new_contract['settings']['prefetch_factor'] = 1
    del new_contract['code_sha256'][OLD_TRAINER]
    new_contract['code_sha256'][NEW_TRAINER] = content_hash(NEW_TRAINER)
    new_hash = fingerprint(new_contract)
    lineage = {'schema_version': 'opening-fusion.loader-migration.v1',
               'reason': 'systemd-oomd stopped prior run for memory pressure',
               'source': str(source), 'source_last_sha256': content_hash(source / 'last.pt'),
               'source_best_sha256': content_hash(source / 'best.pt'),
               'old_contract_fingerprint': old_hash, 'new_contract_fingerprint': new_hash,
               'completed_epoch': last['epoch'], 'best_selection_loss': last['best'],
               'old_workers': old_contract['settings']['workers'], 'old_prefetch_factor': 2,
               'new_workers': args.workers, 'new_prefetch_factor': 1,
               'unchanged': 'model, model weights, optimizer, RNG states, data, batch, seed, loss, budget and early stopping',
               'migration_code_sha256': content_hash(__file__)}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + output.name + '.', dir=str(output.parent)))
    try:
        write_json_atomic(stage / 'contract.json', new_contract)
        write_json_atomic(stage / 'lineage.json', lineage)
        for name, checkpoint in [('last.pt', last), ('best.pt', best)]:
            checkpoint['contract'] = new_contract
            checkpoint['contract_fingerprint'] = new_hash
            checkpoint['resource_transition'] = lineage
            torch.save(checkpoint, str(stage / name))
        report['contract_fingerprint'] = new_hash
        report['resource_transition'] = lineage
        write_json_atomic(stage / 'training_report.json', report)
        write_json_atomic(stage / 'status.json', {'status': 'ready_to_resume', 'completed_epoch': last['epoch'],
                          'next_epoch': last['epoch'] + 1, 'contract_fingerprint': new_hash})
        os.rename(str(stage), str(output))
    except BaseException:
        shutil.rmtree(str(stage), ignore_errors=True)
        raise
    print(json.dumps({'output': str(output), 'completed_epoch': last['epoch'],
                      'best_selection_loss': last['best'], 'workers': args.workers,
                      'prefetch_factor': 1, 'contract_fingerprint': new_hash}))


if __name__ == '__main__':
    main()
