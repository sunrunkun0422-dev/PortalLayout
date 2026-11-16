#!/usr/bin/env python
"""Build a resumable, RGB-only spatial feature cache next to an existing 1-D cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.engine.single_view_prediction import load_bi_layout
from portallayout.opening_benchmark.data import validate_public_input
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--one-d-index', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--raw-root', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--safety-gib', type=float, default=25.)
    args = parser.parse_args()
    inputs = [validate_public_input(json.loads(line)) for line in open(args.inputs) if line.strip()]
    input_map = {x['pano_id']: x for x in inputs}
    if len(input_map) != len(inputs):
        raise ValueError('duplicate public input identity')
    old = json.load(open(args.one_d_index))
    old_map = {x['pano_id']: x for x in old['items']}
    if len(old_map) != len(old['items']) or not set(input_map) <= set(old_map):
        raise ValueError('1-D index has duplicate or missing identities')
    config = Path('configs/layout/zind_all.yaml')
    backbone = Path('checkpoints/Bi_Layout_Net/zind_all/zind_all_best_model.pkl')
    if content_hash(backbone) != old['backbone_checkpoint_sha256']:
        raise ValueError('1-D cache and backbone checkpoint differ')
    code_paths = [Path(__file__), Path('portallayout/models/bi_layout.py'),
                  Path('portallayout/engine/single_view_prediction.py'), config]
    contract = {'schema_version': 'opening-fusion.spatial-cache.v1',
                'inputs_sha256': content_hash(args.inputs),
                'one_d_index_sha256': content_hash(args.one_d_index),
                'backbone_sha256': content_hash(backbone),
                'code_sha256': {str(p): content_hash(p) for p in code_paths},
                'input': 'RGB PIL bicubic 1024x512, divided by 255',
                'feature': 'feature_2d_pyramid[2], adaptive average pool 16x64, float16',
                'ratio': 'predicted layout ratio, float32', 'uses_gt': False}
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'features').mkdir(exist_ok=True)
    cp, journal = out / 'contract.json', out / 'records.jsonl'
    if cp.exists():
        if json.loads(cp.read_text()) != contract:
            raise ValueError('spatial cache contract changed; use a new directory')
    else:
        if journal.exists() or (out / 'index.json').exists():
            raise ValueError('cache journal without contract')
        write_json_atomic(cp, contract)
    records = {}
    if journal.exists():
        data = journal.read_bytes()
        lines = data.splitlines(keepends=True)
        if lines and not lines[-1].endswith(b'\n'):
            (out / ('records.partial.' + hashlib.sha256(data).hexdigest()[:16])).write_bytes(data)
            tmp = out / 'records.recovered.tmp'
            tmp.write_bytes(b''.join(lines[:-1]))
            os.replace(tmp, journal)
            lines = lines[:-1]
        for line in lines:
            row = json.loads(line)
            uid = row['pano_id']
            if uid in records or uid not in input_map:
                raise ValueError('duplicate or unexpected cache journal identity')
            if row['status'] == 'ok':
                path = (out / row['feature_file']).resolve()
                path.relative_to(out)
                if not path.is_file() or content_hash(path) != row['feature_sha256']:
                    raise ValueError('corrupt cached spatial feature: ' + uid)
                if row['image_sha256'] != old_map[uid].get('image_sha256'):
                    raise ValueError('1-D and 2-D feature image hashes differ: ' + uid)
            records[uid] = row
    pending = len(inputs) - len(records)
    required = pending * (1024 * 16 * 64 * 2 + 4096) + int(args.safety_gib * 1024**3)
    free = shutil.disk_usage(out).free
    if free < required:
        raise OSError('insufficient free space: need {} bytes, have {}'.format(required, free))
    if pending:
        torch.set_num_threads(4)
        device = torch.device(args.device)
        model, _ = load_bi_layout(str(config), str(backbone), device, True, strict_checkpoint=True)
        model.eval()
        with journal.open('a') as sink:
            for item in inputs:
                uid = item['pano_id']
                if uid in records:
                    continue
                row = {'pano_id': uid, 'status': 'ok'}
                try:
                    if old_map[uid].get('status') != 'ok':
                        raise ValueError('1-D feature unavailable')
                    image_path = safe_path(args.raw_root, item['image_relative_path'])
                    image_hash = content_hash(image_path)
                    if image_hash != old_map[uid]['image_sha256']:
                        raise ValueError('image changed since 1-D cache')
                    with Image.open(image_path) as img:
                        image = np.asarray(img.convert('RGB').resize((1024, 512), Image.BICUBIC),
                                           dtype=np.float32) / 255.
                    tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())[None].to(device)
                    with torch.inference_mode():
                        pred = model(tensor, return_features=True, return_feature_pyramid=True)
                        spatial = F.adaptive_avg_pool2d(pred['feature_2d_pyramid'][2], (16, 64))
                    spatial = spatial[0].half().cpu().numpy()
                    ratio = pred['ratio'][0].float().cpu().numpy()
                    if spatial.shape != (1024, 16, 64) or not np.isfinite(spatial).all() or not np.isfinite(ratio).all():
                        raise ValueError('unexpected or nonfinite spatial feature/ratio')
                    name = hashlib.sha256(uid.encode()).hexdigest() + '.npz'
                    dest = out / 'features' / name
                    with tempfile.NamedTemporaryFile(dir=str(dest.parent), suffix='.npz', delete=False) as f:
                        tmp = Path(f.name)
                    try:
                        np.savez(tmp, feature_2d=spatial, height_ratio=ratio)
                        os.replace(tmp, dest)
                    finally:
                        if tmp.exists():
                            tmp.unlink()
                    row.update(feature_file='features/' + name, feature_sha256=content_hash(dest),
                               image_sha256=image_hash)
                except (OSError, ValueError, RuntimeError, KeyError) as exc:
                    row.update(status='inference_failed', error=str(exc))
                sink.write(json.dumps(row, separators=(',', ':')) + '\n')
                sink.flush()
                records[uid] = row
                if len(records) % 25 == 0 or row['status'] != 'ok':
                    write_json_atomic(out / 'status.json', {'status': 'running', 'completed': len(records),
                        'total': len(inputs), 'failures': sum(x['status'] != 'ok' for x in records.values())})
    rows = [records[x['pano_id']] for x in inputs]
    failures = sum(x['status'] != 'ok' for x in rows)
    write_json_atomic(out / 'index.json', {'schema_version': 'opening-fusion.spatial-cache.v1',
                      'contract': contract, 'items': rows})
    write_json_atomic(out / 'status.json', {'status': 'complete' if not failures else 'complete_with_failures',
                      'completed': len(rows), 'total': len(inputs), 'failures': failures})
    print(json.dumps({'completed': len(rows), 'total': len(inputs), 'failures': failures}), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
