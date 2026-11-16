#!/usr/bin/env python
"""Resumable fused opening training with bounded data-loader prefetch."""
import argparse
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from portallayout.opening_benchmark.controlled_v2 import ControlledOpeningModel, controlled_loss, dense_record, select_workpoints
from portallayout.opening_benchmark.fused_training import LazyFusionDataset, collate
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def save_atomic(payload, dest):
    with tempfile.NamedTemporaryFile(dir=str(dest.parent), suffix='.pt', delete=False) as temp:
        name = temp.name
    try:
        torch.save(payload, name)
        os.replace(name, dest)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-labels', required=True)
    parser.add_argument('--selection-labels', required=True)
    parser.add_argument('--one-d-index', required=True)
    parser.add_argument('--two-d-index', required=True)
    parser.add_argument('--initial-head', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--variant', choices=('E1', 'E2', 'E3'), required=True)
    parser.add_argument('--salve-predictions', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--cpu-threads', type=int, default=12)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--min-epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, default=None, help='preflight interruption simulation')
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.min_epochs, args.patience) < 1 or args.min_epochs > args.epochs:
        raise ValueError('invalid training budget')
    if args.workers < 0 or args.cpu_threads < 1 or args.lr <= 0:
        raise ValueError('invalid loader or optimizer settings')
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    index1, index2 = json.load(open(args.one_d_index)), json.load(open(args.two_d_index))
    files = ['portallayout/opening_benchmark/controlled_v2.py', 'portallayout/opening_benchmark/fused_model.py', 'portallayout/opening_benchmark/fused_training.py',
             'portallayout/models/cross_scene_matcher.py', 'portallayout/models/opening_representation.py', __file__]
    contract = {'schema_version': 'opening-fusion.training.v1', 'variant': args.variant, 'salve_predictions_sha256': content_hash(args.salve_predictions),
                'train_labels_sha256': content_hash(args.train_labels),
                'selection_labels_sha256': content_hash(args.selection_labels),
                'one_d_index_sha256': content_hash(args.one_d_index),
                'two_d_index_sha256': content_hash(args.two_d_index),
                'backbone_checkpoint_sha256': index1['backbone_checkpoint_sha256'],
                'initial_head_sha256': content_hash(args.initial_head),
                'code_sha256': {p: content_hash(p) for p in files},
                'settings': {'seed': args.seed, 'batch_size': args.batch_size, 'workers': args.workers,
                             'cpu_threads': args.cpu_threads, 'prefetch_factor': 1 if args.workers else None,
                             'lr': args.lr, 'epochs': args.epochs, 'min_epochs': args.min_epochs,
                             'patience': args.patience, 'optimizer': 'Adam', 'backbone_frozen': True,
                             'target': 'raw_zind_door_opening_unreviewed', 'device': args.device,
                             'train_object_gt_jitter': False, 'evaluation_inference_gt': False},
                'selection_metric': 'selection loss and max joint recall under selection SALVe budget',
                'exposure': 'backbone and original A pretraining exposure unknown'}
    contract_path = out / 'contract.json'
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError('training contract differs from prior run')
    else:
        if args.resume or (out / 'last.pt').exists():
            raise ValueError('resume checkpoint requires a matching contract')
        write_json_atomic(contract_path, contract)
    if index2['contract']['one_d_index_sha256'] != content_hash(args.one_d_index):
        raise ValueError('spatial cache belongs to a different 1-D cache')
    init = torch.load(args.initial_head, map_location='cpu')
    if init['backbone_checkpoint_sha256'] != index1['backbone_checkpoint_sha256']:
        raise ValueError('initial head and feature backbone disagree')
    train_rows, val_rows = rows(args.train_labels), rows(args.selection_labels)
    train_ids = {x['pano_id'] for x in train_rows}
    val_ids = {x['pano_id'] for x in val_rows}
    if (len(train_ids) != len(train_rows) or len(val_ids) != len(val_rows) or train_ids & val_ids or
            {x['house_id'] for x in train_rows} & {x['house_id'] for x in val_rows}):
        raise ValueError('train and selection must be unique and house-disjoint')
    dataset = LazyFusionDataset(train_rows, index1, Path(args.one_d_index).parent,
                                index2, Path(args.two_d_index).parent)
    validation = LazyFusionDataset(val_rows, index1, Path(args.one_d_index).parent,
                                   index2, Path(args.two_d_index).parent)
    if not len(dataset) or not len(validation):
        raise ValueError('empty train or selection dataset')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    model = ControlledOpeningModel(variant=args.variant, feature_dim=init['feature_dim'], hidden_dim=init['hidden_dim'],
                              kernel_size=init['kernel_size'], prior_strength=init['prior_strength'],
                              prior_relative_scale=init['prior_relative_scale']).to(device)
    model.initialize_legacy(init)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    salve_rows = rows(args.salve_predictions)
    salve = {r['pano_id']:r for r in salve_rows}
    labels_by_id = {r['pano_id']:r for r in val_rows}
    if len(salve)!=len(salve_rows) or set(salve)!=set(labels_by_id):raise ValueError('SALVe selection identities differ')
    best_recall_key = None
    start, stale, best, history = 0, 0, float('inf'), []
    if args.resume:
        # PyTorch 1.12 Adam expects its scalar step counters on CPU when
        # capturable=False; optimizer.load_state_dict moves parameter buffers.
        checkpoint = torch.load(out / 'last.pt', map_location='cpu')
        if checkpoint['contract_fingerprint'] != fingerprint(contract):
            raise ValueError('resume fingerprint differs')
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        random.setstate(checkpoint['python_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in checkpoint['cuda_rng']])
        start, stale, best, history = checkpoint['epoch'], checkpoint['stale'], checkpoint['best'], checkpoint['history']
        best_recall_key = tuple(checkpoint['best_recall_key']) if checkpoint.get('best_recall_key') is not None else None
    elif (out / 'last.pt').exists():
        raise ValueError('checkpoint exists; use --resume')
    for epoch in range(start, args.epochs):
        started = time.monotonic()
        generator = torch.Generator().manual_seed(args.seed + epoch)
        loader_options = {'prefetch_factor': 1} if args.workers else {}
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
                            num_workers=args.workers, collate_fn=collate, pin_memory=device.type == 'cuda',
                            **loader_options)
        val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                                collate_fn=collate, pin_memory=device.type == 'cuda', **loader_options)
        model.train()
        train_sum, train_count = 0., 0
        for step, batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = controlled_loss(model, batch, device)
            detail = {'total':float(loss.detach())}
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            train_sum += float(loss.detach()) * len(batch['pano_id'])
            train_count += len(batch['pano_id'])
            if step % 100 == 0:
                write_json_atomic(out / 'status.json', {'status': 'running', 'epoch': epoch + 1,
                    'epochs': args.epochs, 'training_images_done': train_count, 'training_images': len(dataset),
                    'step': step, 'latest_loss': detail, 'contract_fingerprint': fingerprint(contract)})
        model.eval()
        val_sum, val_count = 0., 0
        predictions = {}
        old_random_state = random.getstate()
        random.seed(args.seed + 100000)
        with torch.inference_mode():
            for batch in val_loader:
                loss, output = controlled_loss(model, batch, device)
                for row in dense_record(model, batch, output):
                    if row['pano_id'] in predictions:raise ValueError('duplicate selection prediction')
                    predictions[row['pano_id']] = row
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite validation loss')
                val_sum += float(loss) * len(batch['pano_id'])
                val_count += len(batch['pano_id'])
        random.setstate(old_random_state)
        val_loss = val_sum / val_count
        workpoints = select_workpoints(labels_by_id, predictions, salve, args.variant)
        selected = workpoints.get('workpoints',{}).get('equal_C',{})
        recall_key = (selected['joint_recall'], -selected['unmatched_per_image'], -selected['candidates_per_image']) if selected.get('status') == 'selected' and selected.get('joint_recall') is not None else None
        recall_improved = recall_key is not None and (best_recall_key is None or recall_key > best_recall_key)
        if recall_improved:best_recall_key=recall_key
        write_json_atomic(out / ('selection_epoch_%02d.json' % (epoch+1)), workpoints)
        improved = val_loss < best
        best = min(best, val_loss)
        stale = 0 if improved else stale + 1
        history.append({'epoch': epoch + 1, 'train_loss': train_sum / train_count,
                        'selection_loss': val_loss, 'seconds': time.monotonic() - started,
                        'train_images': train_count, 'selection_images': val_count,
                        'workpoints': workpoints.get('workpoints',{}),
                        'peak_allocated_mib': (round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)
                                               if device.type == 'cuda' else None)})
        checkpoint = {'schema_version': 'opening-fusion.checkpoint.v1', 'mode': model.mode, 'variant': args.variant,
                      'salve_predictions_sha256': content_hash(args.salve_predictions), 'best_recall_key': best_recall_key,
                      'epoch': epoch + 1, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'contract': contract, 'contract_fingerprint': fingerprint(contract), 'stale': stale,
                      'best': best, 'history': history, 'python_rng': random.getstate(),
                      'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
                      'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}
        if improved:
            save_atomic(checkpoint, out / 'best_loss.pt')
        if recall_improved:
            save_atomic(checkpoint, out / 'best_recall.pt')
        save_atomic(checkpoint, out / 'last.pt')
        stopped = epoch + 1 >= args.min_epochs and stale >= args.patience
        status = 'early_stopped' if stopped else 'complete' if epoch + 1 == args.epochs else 'running'
        report = {'status': status, 'variant': args.variant, 'salve_predictions_sha256': content_hash(args.salve_predictions), 'epoch': epoch + 1, 'best_selection_loss': best, 'best_recall_key': best_recall_key,
                  'history': history, 'contract_fingerprint': fingerprint(contract)}
        write_json_atomic(out / 'training_report.json', report)
        write_json_atomic(out / 'status.json', report)
        print(json.dumps(history[-1]), flush=True)
        if stopped or (args.stop_after is not None and epoch + 1 >= args.stop_after):
            break


if __name__ == '__main__':
    main()
