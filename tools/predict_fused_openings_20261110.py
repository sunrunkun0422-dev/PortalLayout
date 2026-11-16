#!/usr/bin/env python
"""Export predictions from public RGB identities and frozen features only."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from portallayout.opening_benchmark.data import validate_public_input
from portallayout.opening_benchmark.fused_inference import infer_dense, infer_objects, load_fused_checkpoint
from portallayout.opening_benchmark.fused_training import LazyFusionDataset
from portallayout.utils.room_feature_cache import content_hash


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', required=True)
    p.add_argument('--one-d-index', required=True)
    p.add_argument('--two-d-index', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--threshold', type=float)
    p.add_argument('--center-threshold', type=float)
    args = p.parse_args()
    if (args.threshold is None) != (args.center_threshold is None):
        raise ValueError('both thresholds must be provided for object export')
    with open(args.inputs) as f:
        inputs = [validate_public_input(json.loads(x)) for x in f if x.strip()]
    if len({x['pano_id'] for x in inputs}) != len(inputs):
        raise ValueError('duplicate public image identity')
    one, two = json.load(open(args.one_d_index)), json.load(open(args.two_d_index))
    if two['contract']['one_d_index_sha256'] != content_hash(args.one_d_index):
        raise ValueError('1-D and 2-D cache contracts disagree')
    index1, index2 = ({x['pano_id']: x for x in index['items']} for index in (one, two))
    if len(index1) != len(one['items']) or len(index2) != len(two['items']):
        raise ValueError('duplicate cache identity')
    model, checkpoint = load_fused_checkpoint(args.checkpoint, args.device)
    if one['backbone_checkpoint_sha256'] != two['contract']['backbone_sha256']:
        raise ValueError('one- and two-dimensional backbone differs')
    # Compare actual backbone checkpoint, not the image-specific cache index.
    if checkpoint['contract']['backbone_checkpoint_sha256'] != one['backbone_checkpoint_sha256']:
        raise ValueError('checkpoint and inference backbone differ')
    checkpoint_hash = content_hash(args.checkpoint)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError('refusing to overwrite prediction export')
    with tempfile.NamedTemporaryFile(mode='w', dir=str(destination.parent), suffix='.partial', delete=False) as sink:
        temporary = Path(sink.name)
        try:
            for identity in inputs:
                uid = identity['pano_id']
                record = dict(identity, source_method='fusion_' + model.mode,
                              checkpoint_sha256=checkpoint_hash)
                a, b = index1.get(uid), index2.get(uid)
                if a is None or b is None:
                    record.update(status='prediction_missing', error='feature identity missing')
                elif a.get('status') != 'ok' or b.get('status') != 'ok':
                    record.update(status='inference_failed', error='feature extraction failed')
                else:
                    try:
                        if a['image_sha256'] != b['image_sha256']:
                            raise ValueError('cached features came from different image content')
                        x = LazyFusionDataset.read(Path(args.one_d_index).resolve().parent, a)
                        y = LazyFusionDataset.read(Path(args.two_d_index).resolve().parent, b)
                        def tensor(array):
                            return torch.from_numpy(np.asarray(array, dtype=np.float32).copy())[None].to(args.device)
                        values = (tensor(x['feature_1d']), tensor(y['feature_2d']),
                                  tensor(x['depth_enclosed']), tensor(x['depth_extended']),
                                  tensor(np.asarray(y['height_ratio']).reshape(-1)[:1]))
                        prediction, dense = infer_dense(model, values)
                        record.update(status='ok', **dense)
                        if args.threshold is not None:
                            trace, objects = infer_objects(model, identity, values, dense, prediction,
                                                           args.threshold, args.center_threshold)
                            record.update(status='ok' if trace['candidates'] else 'no_candidates',
                                          candidates=trace['candidates'], candidates_before_dedup=trace['before_dedup'],
                                          dropped_candidates=trace['dropped'], objects=objects,
                                          threshold=args.threshold, center_threshold=args.center_threshold)
                    except (ValueError, OSError, RuntimeError, KeyError) as exc:
                        record.update(status='inference_failed', error=str(exc))
                sink.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
            sink.flush()
            os.fsync(sink.fileno())
        except BaseException:
            raise
    os.replace(temporary, destination)
    print(json.dumps({'output': str(destination), 'images': len(inputs)}))


if __name__ == '__main__':
    main()
