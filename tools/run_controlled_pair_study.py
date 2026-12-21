"""Apply frozen detector workpoints to a public manifest and score with one matcher."""
import argparse
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from portallayout.datasets.zind_floor_dataset import safe_path
from portallayout.opening_benchmark.adapters import prediction_record
from portallayout.opening_benchmark.controlled_frontend import decode_batch, load_detector
from portallayout.opening_benchmark.data import validate_public_input
from portallayout.opening_benchmark.features import _load_head
from portallayout.opening_benchmark.io import read_json, read_jsonl, write_jsonl
from portallayout.opening_benchmark.matcher import match_external_pairs
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic


def run(args):
    torch.set_num_threads(2)
    inputs = [validate_public_input(v) for v in read_jsonl(args.inputs)]
    pairs = read_jsonl(args.pairs)
    index = read_json(args.cache/'index.json')
    backbone = index['backbone_checkpoint_sha256']
    aux_hash = content_hash(args.auxiliary)
    aux_model, state = _load_head(args.auxiliary, args.device)
    if state['model_type'] != 'A' or state['backbone_checkpoint_sha256'] != backbone:
        raise ValueError('common A and inference backbone differ')
    models, points, hashes = {}, {}, {}
    for variant, budget in [('E1','equal_C'), ('E2','equal_C'), ('E2','high_recall')]:
        name = variant + '_' + budget
        stem = variant + '_seed' + str(args.seed)
        checkpoint = args.controlled/'training'/stem/'best_recall.pt'
        workpoints = args.controlled/'workpoints'/(stem + '.json')
        model, points[name] = load_detector(checkpoint, workpoints, budget, backbone, args.device)
        models[variant] = model
        hashes[name] = dict(checkpoint_sha256=content_hash(checkpoint), workpoints_sha256=content_hash(workpoints))
    preds = {name: [] for name in points}
    auxiliary = []
    views = {x['pano_id']: x for x in index['items']}
    if len(views) != len(index['items']) or len({v['pano_id'] for v in inputs}) != len(inputs):
        raise ValueError('duplicate view identity')
    for v in inputs:
        uid = v['pano_id']
        ref = views.get(uid, {'status':'prediction_missing'})
        base = (uid, v['house_id'], v['floor_id'])
        status = ref['status']
        error = ref.get('error')
        if status == 'ok':
            try:
                path = safe_path(args.cache, ref['feature_file'])
                if content_hash(path) != ref['feature_sha256']:
                    raise ValueError('corrupt feature cache')
                with np.load(path, allow_pickle=False) as arrays:
                    tokens, spatial, enc, ext, ratio = [torch.from_numpy(arrays[k]).float()[None].to(args.device)
                        for k in ('feature_1d','feature_2d','depth_enclosed','depth_extended','ratio')]
                with torch.inference_mode():
                    prob = aux_model(tokens, enc, ext)['opening_probability'][0].tolist()
                    dense = {k: m(tokens, spatial.half().float(), enc, ext, ratio) for k,m in models.items()}
                decoded = {k: decode_batch(dense[k.split('_')[0]], t)[0] for k,t in points.items()}
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                status, error = 'inference_failed', str(exc)
        auxiliary.append(dict(pano_id=uid, source_method='A', checkpoint_sha256=aux_hash, status=status,
                              probability=prob if status == 'ok' else None))
        for name in points:
            items = decoded[name] if status == 'ok' else []
            preds[name].append(prediction_record(*base, name, 'no_candidates' if status=='ok' and not items else status,
                                                 items, error=error, **hashes[name]))
    salve = read_jsonl(args.salve)
    if (len(salve) != len(inputs) or {r['pano_id'] for r in salve} != {v['pano_id'] for v in inputs}
            or any(r['source_method'] != 'C' for r in salve)):
        raise ValueError('SALVe export and input manifest differ')
    preds['C'] = salve
    write_jsonl(args.output/"auxiliary.jsonl", auxiliary)
    summary = dict(role='uncalibrated_development_diagnostic', seed=args.seed, threshold=0.,
                   inputs_sha256=content_hash(args.inputs), pairs_sha256=content_hash(args.pairs),
                   cache_index_sha256=content_hash(args.cache/'index.json'), auxiliary_sha256=aux_hash,
                   matcher_sha256=content_hash(args.matcher), salve_sha256=content_hash(args.salve),
                   detectors=hashes, workpoints=points, methods={})
    for method, predictions in preds.items():
        decisions = match_external_pairs(pairs, predictions, auxiliary, index, args.cache, args.matcher,
                                         0., args.device, diagnostic_allow_unverified=True, report_rankings=True)
        write_jsonl(args.output/(method+'.predictions.jsonl'), predictions)
        write_jsonl(args.output/(method+'.decisions.jsonl'), decisions)
        summary['methods'][method] = dict(views=dict(Counter(x['status'] for x in predictions)),
            pairs=dict(Counter(x['status'] for x in decisions)), candidates=sum(len(x['candidates']) for x in predictions))
    write_json_atomic(args.output/'summary.json',summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','pairs','cache','auxiliary','controlled','matcher','salve','output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    destination = args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError('use a new study output directory')
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        args.output = Path(stage)/'results'
        args.output.mkdir()
        run(args)
        args.output.rename(destination)
