#!/usr/bin/env python
"""Compare frozen-feature data-loader parallelism without modifying training."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from portallayout.opening_benchmark.fused_training import LazyFusionDataset, collate
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


class Samples(Dataset):
    def __init__(self, rows, root1, root2):
        self.rows, self.root1, self.root2 = rows, root1, root2

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        uid, a, b = self.rows[i]
        one = LazyFusionDataset.read(self.root1, a)
        two = LazyFusionDataset.read(self.root2, b)
        return {'pano_id': uid,
                'feature_1d': torch.from_numpy(one['feature_1d']).float(),
                'feature_2d': torch.from_numpy(two['feature_2d']).float(),
                'enclosed': torch.from_numpy(one['depth_enclosed']).float(),
                'extended': torch.from_numpy(one['depth_extended']).float(),
                'ratio': torch.as_tensor(two['height_ratio']).float().reshape(-1)[0],
                'target': torch.zeros(256), 'center': torch.zeros(256),
                'width': torch.zeros(256), 'offset': torch.zeros(256),
                'regvalid': torch.zeros(256, dtype=torch.bool), 'instances': [], 'collisions': 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--one-d-index', required=True)
    p.add_argument('--two-d-index', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--per-setting', type=int, default=160)
    p.add_argument('--workers', type=int, nargs='+', default=[2, 4, 8, 12])
    args = p.parse_args()
    if args.per_setting < 16 or any(x < 1 for x in args.workers):
        raise ValueError('invalid benchmark settings')
    index1, index2 = json.load(open(args.one_d_index)), json.load(open(args.two_d_index))
    one = {x['pano_id']: x for x in index1['items'] if x['status'] == 'ok'}
    two = {x['pano_id']: x for x in index2['items'] if x['status'] == 'ok'}
    ids = sorted(set(one) & set(two))
    random.Random(20261110).shuffle(ids)
    need = len(args.workers) * args.per_setting
    if len(ids) < need:
        raise ValueError('not enough independent views')
    torch.set_num_threads(1)
    root1, root2 = Path(args.one_d_index).resolve().parent, Path(args.two_d_index).resolve().parent
    results = []
    for position, workers in enumerate(args.workers):
        selected = ids[position * args.per_setting:(position + 1) * args.per_setting]
        dataset = Samples([(uid, one[uid], two[uid]) for uid in selected], root1, root2)
        loader = DataLoader(dataset, batch_size=16, num_workers=workers, shuffle=False,
                            collate_fn=collate, pin_memory=False)
        started, seen = time.monotonic(), 0
        for batch in loader:
            seen += len(batch['pano_id'])
        elapsed = time.monotonic() - started
        result = {'workers': workers, 'images': seen, 'seconds': elapsed, 'images_per_second': seen / elapsed}
        results.append(result)
        print(json.dumps(result), flush=True)
    report = {'benchmark': 'feature loading only, distinct random public views; existing training continues concurrently',
              'caveat': 'mechanical-disk cache and competing training make results approximate',
              'one_d_index_sha256': content_hash(args.one_d_index), 'two_d_index_sha256': content_hash(args.two_d_index),
              'code_sha256': content_hash(__file__), 'results': results}
    write_json_atomic(args.output, report)


if __name__ == '__main__':
    main()
