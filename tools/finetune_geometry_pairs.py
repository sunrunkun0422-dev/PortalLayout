"""Fixed diagnostic adaptation of R04 to E2 fit-house proposals, then paired selection replay."""
import argparse
from collections import Counter
from pathlib import Path
import random

import numpy as np
import torch

from portallayout.datasets.opening_pair_supervision import associate_candidates, complete_targets, pair_cells
from portallayout.datasets.zind_floor_dataset import iter_floor_pairs
from portallayout.engine.opening_pair_training import pair_objective
from portallayout.opening_benchmark.controlled_frontend import decode_batch, load_detector
from portallayout.opening_benchmark.features import _load_head
from portallayout.opening_benchmark.io import read_json, read_jsonl, write_jsonl
from portallayout.opening_benchmark.matcher import external_prediction_record, match_external_pairs
from portallayout.utils.frozen_opening_cache import pair_views
from portallayout.utils.opening_pair_checkpoint import checkpoint_payload, load_checkpoint, save_checkpoint
from portallayout.utils.opening_representation_adapter import prepare_opening_representation_batch
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic, fingerprint

BASE = Path('experiments/portallayout_design10_20261105')
STUDY = Path('outputs/controlled_pair_study_20261122')
INITIAL = BASE/'R04/pipeline_seed123/diagnostic_pairs/checkpoint.pt'
AUX = Path('outputs/opening_recall_comparison_20261108/opening_A_full_training_20261110/train/best.pt')
DEVICE = 'cuda:0'


@torch.no_grad()
def encode_fit_view(uid, arrays, encoder, head, aux, thresholds):
    keys = ('feature_1d', 'feature_2d', 'depth_enclosed', 'depth_extended', 'ratio')
    tok, spatial, enc, ext, height = [torch.from_numpy(arrays[k]).float()[None].to(DEVICE) for k in keys]
    proposals = decode_batch(head(tok, spatial, enc, ext, height), thresholds)[0]
    prob = aux(tok, enc, ext)['opening_probability'][0].tolist()
    pred = dict(pano_id=uid, source_method='E2_high_recall', status='ok' if proposals else 'no_candidates',
                candidates=proposals)
    record, arrays = external_prediction_record(uid, pred, arrays, prob)
    batch = prepare_opening_representation_batch([record], [arrays], DEVICE)
    view = pair_views(encoder(*batch.encoder_inputs(), return_diagnostics=True), batch)[0]
    record['tensor_spec'] = {'depth_enclosed': {'shape': list(arrays['depth_enclosed'].shape)}}
    return record, view


def prepare(encoder, output):
    cohort = read_json(BASE/'R01/cohort.json')
    houses = set(cohort['roles']['fit'])
    if houses.intersection(set().union(*(v for k,v in cohort['roles'].items() if k != 'fit'))):
        raise ValueError('house role overlap')
    dataset = Path(cohort['dataset_root'])
    cache = BASE/'R01/frontend_cache_development'
    spec = read_json(cache/'cache_contract.json')
    backbone = spec['contract']['models']['bi_weights_sha256']
    cfg = read_json('configs/controlled_floor_frontend_e2.json')
    checkpoint = Path(cfg['opening_checkpoint'])
    wp = Path(cfg['prediction']['controlled_workpoints'])
    head, thresholds = load_detector(checkpoint, wp, 'high_recall', backbone, DEVICE)
    frozen = read_json(STUDY/'frozen/seed123/summary.json')
    aux, state = _load_head(AUX, DEVICE)
    if (content_hash(AUX) != frozen['auxiliary_sha256'] or state['backbone_checkpoint_sha256'] != backbone
            or content_hash(INITIAL) != frozen['matcher_sha256'] or thresholds != frozen['workpoints']['E2_high_recall']
            or content_hash(checkpoint) != frozen['detectors']['E2_high_recall']['checkpoint_sha256']):
        raise ValueError('frozen model mismatch')
    floor_cache = {f['floor_uid']:f for f in (read_json(p) for p in sorted((cache/'floors').glob('*.json')))}
    fit_views, rows, counts, sources = {}, [], Counter(), {}
    for floor in cohort['cohort']:
        if floor['role'] != 'fit':
            continue
        house, fid = floor['house_id'], floor['floor_uid']
        saved = floor_cache[fid]
        if house not in houses or saved['contract_fingerprint'] != spec['fingerprint']:
            raise ValueError('invalid fit cache')
        label_dir = dataset/'labels'/fid
        for name in ('floor_gt.json', 'portal_links.jsonl', 'observations_gt.jsonl'):
            sources[str(label_dir/name)] = content_hash(label_dir/name)
        labels = {v['observation_id']:v for v in read_jsonl(label_dir/'observations_gt.jsonl')}
        scale = read_json(label_dir/'floor_gt.json')['metric_scale']
        associations, gt = {}, {}
        for ref in saved['observations']:
            if ref['status'] != 'predicted':
                counts['unavailable_views'] += 1
                continue
            uid = ref['observation_id']
            meta = read_json(cache/ref['metadata_file'])
            path = cache/ref['tensor_file']
            sources[str(path)] = content_hash(path)
            if sources[str(path)] != meta['tensor_sha256'] or uid != meta['observation_id']:
                raise ValueError('incorrect fit tensor')
            with np.load(path, allow_pickle=False) as data:
                arrays = {k:data[k] for k in ('feature_1d','feature_2d','ratio','depth_enclosed','depth_extended')}
            record, fit_views[uid] = encode_fit_view(uid, arrays, encoder, head, aux, thresholds)
            associations[uid], gt[uid] = associate_candidates(record, labels[uid])
        for pair in iter_floor_pairs(label_dir, list(associations)):
            if pair['same_room_gt'] or not pair['supervision_masks']['room_membership']:
                continue
            a, b = pair['observation_a'], pair['observation_b']
            cells = pair_cells(pair, associations[a], associations[b], gt[a], gt[b], scale)
            positive = bool((cells == 1).any())
            if not positive and not (pair['physical_portal_label']=='no_shared' and pair['evidence'] and (cells == 0).any()):
                continue
            ta, tb = complete_targets(cells)
            rows.append(dict(pair_id=pair['pair_id'], house_id=house, a=a, b=b, positive=positive,
                target_a=ta, target_b=tb, weak_cells=cells.tolist(),
                candidate_ids_a=[v['candidate_id'] for v in associations[a]],
                candidate_ids_b=[v['candidate_id'] for v in associations[b]]))
            for val, key in ((1,'positive_cells'),(0,'negative_cells'),(-1,'unknown_cells')):
                counts[key] += int((cells == val).sum())
    contract = dict(role='fit_geometry_diagnostic', frontend_seed=123, init_sha256=content_hash(INITIAL),
        aux_sha256=content_hash(AUX), detector_sha256=content_hash(checkpoint), workpoints_sha256=content_hash(wp),
        source_hashes=sources, fit_houses=sorted(houses), contributing_houses=sorted({r['house_id'] for r in rows}),
        fit_views=len(fit_views), positive_pairs=sum(r['positive'] for r in rows),
        negative_pairs=sum(not r['positive'] for r in rows), counts=counts, steps=200, lr=1e-5,
        batch='one_positive_one_certified_negative', seed=123, objective='known_cells', encoder_frozen=True,
        selection_rule='fixed_final_step', device=DEVICE, fit_rows_fingerprint=fingerprint(rows))
    write_json_atomic(output/'contract.json', contract)
    write_jsonl(output/'fit_rows.jsonl', rows)
    return fit_views, rows, contract


def train(output):
    encoder, matcher, _ = load_checkpoint(INITIAL, DEVICE)
    encoder.eval()
    views, rows, contract = prepare(encoder, output)
    pools = [[r for r in rows if r['positive'] == value] for value in (True, False)]
    if not all(pools):
        raise ValueError('missing fit support')
    opt = torch.optim.Adam(matcher.parameters(), lr=contract['lr'])
    rng = random.Random(contract['seed'])
    matcher.train()
    history = []
    for step in range(1, contract['steps']+1):
        opt.zero_grad()
        losses, ids = [], []
        for pool in pools:
            r = rng.choice(pool)
            out = matcher(views[r['a']], views[r['b']])
            loss, _ = pair_objective(out, r, 'known_cells')
            if loss is None or not torch.isfinite(loss):
                raise ValueError('unusable fit loss for ' + r['pair_id'])
            losses.append(loss)
            ids.append(r['pair_id'])
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(matcher.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        history.append(dict(step=step, loss=float(loss.detach()), sampled_pairs=ids))
    save_checkpoint(output/'matcher.pt', checkpoint_payload(encoder, matcher, training_status='smoke_trained',
                    training_contract=contract, steps=step))
    write_jsonl(output/'history.jsonl', history)


def evaluate(output):
    pairs = read_jsonl(STUDY/'review/pairs.jsonl')
    geometry = STUDY/'geometry_20261123'
    summary = read_json(geometry/'summary.json')
    excluded = set(summary['excluded_pair_ids'])
    evidence = read_jsonl(geometry/'per_pair.jsonl')
    index = read_json(STUDY/'cache/index.json')
    details, report = [], []
    for seed in (123,456,789):
        folder = STUDY/'frozen'/('seed'+str(seed))
        for method in ('E2_equal_C','E2_high_recall'):
            pred = folder/(method+'.predictions.jsonl')
            ref = folder/(method+'.decisions.jsonl')
            if any(content_hash(p) != summary['source_sha256'][str(p)] for p in (pred, ref)):
                raise ValueError('changed frozen outputs')
            spec = read_json(folder/'summary.json')
            if (content_hash(STUDY/'cache/index.json') != spec['cache_index_sha256'] or
                    content_hash(STUDY/'review/pairs.jsonl') != spec['pairs_sha256']):
                raise ValueError('changed selection manifest')
            decisions = match_external_pairs(pairs, read_jsonl(pred), read_jsonl(folder/'auxiliary.jsonl'), index,
                STUDY/'cache', output/'matcher.pt', 0., DEVICE, diagnostic_allow_unverified=True, report_rankings=True)
            write_jsonl(output/('seed%d_%s.jsonl' % (seed, method)), decisions)
            old, new = ({d['pair_id']:d for d in records} for records in (read_jsonl(ref), decisions))
            for mode in ('one_to_one','unique_overlap'):
                results = {'before':Counter(), 'after':Counter()}
                for e in evidence:
                    if (e['seed'],e['method'],e['iou']) != (seed,method,.5) or e['pair_id'] in excluded:
                        continue
                    cells = (e if mode=='one_to_one' else e.get(mode,{})).get('target_candidate_pairs',[])
                    row = dict(seed=seed, method=method, mode=mode, pair_id=e['pair_id'], label=e['label'], entry=bool(cells))
                    for key, group in [('before',old),('after',new)]:
                        d = group[e['pair_id']]
                        if d['status'] not in ('accepted','no_match','no_candidates'):
                            raise ValueError('unavailable selection decision')
                        top = d.get('forced_rankings',{}).get('matcher',{})
                        hit = d['status']=='accepted' and [d['candidate_a'],d['candidate_b']] in cells
                        ranking = [top.get('candidate_a'),top.get('candidate_b')] in cells
                        row[key] = dict(status=d['status'], hit=hit, ranking=ranking)
                        results[key].update(dict(pairs=1,positive=e['label']=='positive',entered=bool(cells),
                            top1=ranking, hit=hit, negative=e['label']=='negative',
                            false_accept=e['label']=='negative' and d['status']=='accepted'))
                    details.append(row)
                report.append(dict(seed=seed, method=method, mode=mode, **results))
    write_jsonl(output/'comparison.jsonl', details)
    write_json_atomic(output/'report.json',dict(role='selection_geometry_diagnostic', results=report,
                     checkpoint_sha256=content_hash(output/'matcher.pt'), threshold=0., iou=.5))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(123)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    train(args.output)
    evaluate(args.output)
