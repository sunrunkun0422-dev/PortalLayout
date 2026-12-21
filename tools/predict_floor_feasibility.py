"""Frozen, prediction-only R04 transfer diagnostic. The native contract is tested separately."""
import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from portallayout.engine.floor_layout_pipeline import FloorModelBundle, estimate_floor
from portallayout.geometry.exploratory_floor_pose import predict_exploratory_pair
from portallayout.models.opening_pair_matcher import mutual_matches
from portallayout.opening_benchmark.controlled_frontend import decode_batch, load_detector
from portallayout.opening_benchmark.controlled_v2 import controlled_candidates
from portallayout.opening_benchmark.features import _load_head
from portallayout.opening_benchmark.io import read_json, write_jsonl
from portallayout.opening_benchmark.matcher import external_prediction_record, fixed_candidate_rankings
from portallayout.utils.frozen_opening_cache import FrozenOpeningCache, pair_views
from portallayout.utils.opening_representation_adapter import prepare_opening_representation_batch
from portallayout.utils.pose_inference_guard import inference_guard
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic
from tools.prepare_floor_feasibility import AUX, CONTROL, DEFAULT, MATCHER, STUDY, freeze


def encode(record, arrays, bundle):
    batch = prepare_opening_representation_batch([record], [arrays], bundle.device)
    return pair_views(bundle.encoder(*batch.encoder_inputs(), return_diagnostics=True), batch)[0]


def heads(cache, device):
    backbone = cache.cache.contract['models']['bi_weights_sha256']
    aux, state = _load_head(AUX, device)
    if state['backbone_checkpoint_sha256'] != backbone:
        raise ValueError('auxiliary backbone changed')
    original = read_json(CONTROL/'workpoints/A_initial.json')
    if content_hash(AUX) != original['checkpoint_sha256']:
        raise ValueError('original A workpoint mismatch')
    models = {}
    for name in ('E2','E3'):
        stem = name+'_seed123'
        models[name] = load_detector(CONTROL/'training'/stem/'best_recall.pt',
            CONTROL/'workpoints'/(stem+'.json'), 'high_recall', backbone, device)
    return aux, original['workpoints']['high_recall'], models


def native_openings(prediction):
    return [dict(candidate_id=o['candidate_id'], **o['interval'], endpoints_local=o['endpoints_local'],
                 native_candidate_id=o.get('native_candidate_id')) for o in prediction['openings']]


def independent_check(uid, path, arrays, native, model, thresholds, device):
    args = [torch.from_numpy(arrays[k]).float()[None].to(device)
            for k in ('feature_1d','feature_2d','depth_enclosed','depth_extended','ratio')]
    args[1] = args[1].half().float()
    dense = model(*args)
    candidates = decode_batch(dense, thresholds)[0]
    record, _ = external_prediction_record(path, dict(pano_id=path,status='ok',candidates=candidates,
        source_method='E3'), arrays, dense['opening_probability'][0].cpu().numpy())
    left = {x['native_candidate_id']:x for x in native['openings']}
    right = {x['candidate_id']:x for x in record['prediction']['openings']}
    endpoint_errors, angular_errors = [], []
    endpoint_status_mismatches = 0
    for key in left.keys() & right.keys():
        a, b = left[key], right[key]
        for field in ('u_start','u_end'):
            angular_errors.append(abs((a['interval'][field]-b['interval'][field]+.5)%1.-.5))
        if (a['endpoints_local'] is None) != (b['endpoints_local'] is None):
            endpoint_status_mismatches += 1
        elif a['endpoints_local'] is not None:
            endpoint_errors.append(float(np.max(np.abs(np.subtract(a['endpoints_local'],b['endpoints_local'])))))
    return dict(observation_id=uid, same_candidate_ids=left.keys()==right.keys(),
                only_floor=sorted(left.keys()-right.keys()), only_standalone=sorted(right.keys()-left.keys()),
                endpoint_status_mismatches=endpoint_status_mismatches,
                max_interval_delta_turns=max(angular_errors,default=None),
                max_endpoint_delta_height_units=max(endpoint_errors,default=None))


def controlled_views(uid, arrays, bundle, models):
    aux, point, detectors = models
    values = [torch.from_numpy(arrays[k]).float()[None].to(bundle.device)
              for k in ('feature_1d','feature_2d','depth_enclosed','depth_extended','ratio')]
    token, spatial, enclosed, extended, height = values
    prob = aux(token, enclosed, extended)['opening_probability'][0].cpu().numpy()
    candidates = {'A':controlled_candidates(prob, dense_threshold=point['dense_threshold'],
                   center_threshold=None, nms_iou=point['nms_iou'])['candidates']}
    for name,(model, thresholds) in detectors.items():
        candidates[name] = decode_batch(model(token, spatial, enclosed, extended, height), thresholds)[0]
    views, boxes = {}, {}
    for name, items in candidates.items():
        record, data = external_prediction_record(uid, dict(pano_id=uid,source_method=name,
            status='ok' if items else 'no_candidates',candidates=items), arrays, prob)
        boxes[name] = [dict(candidate_id=o['candidate_id'], **o['interval'], endpoints_local=o['endpoints_local'])
                       for o in record['prediction']['openings']]
        if name != 'A':
            views[name] = (record, encode(record, data, bundle))
    return views, boxes


def common_pair(left, right, bundle):
    a, va = left
    b, vb = right
    result = bundle.matcher(va, vb)
    pairs = [dict(candidate_id_a=va.candidate_ids[m['index_a']], candidate_id_b=vb.candidate_ids[m['index_b']],
                  confidence=m['confidence']) for m in mutual_matches(result, 0.)]
    rankings = fixed_candidate_rankings(va,vb,result,a,b) if result['status']=='assigned' else {}
    return dict(numerical_status=result['status'], matches=pairs, rankings=rankings)


def predict_floor(floor, cache, bundle, models, paired, parity, config_hash, dest):
    manifest = read_json(floor['manifest'])
    if content_hash(floor['manifest']) != floor['manifest_sha256']:
        raise ValueError('floor manifest changed')
    ids = sorted(manifest['observation_order'])
    cache_floors = {f['floor_uid']: f for f in cache.floors}
    if sorted(cache_floors[floor['floor_uid']]['observation_order']) != ids:
        raise ValueError('cache floor inventory mismatch')
    receipt = dict(config=config_hash, manifest_sha256=floor['manifest_sha256'],
                   frontend_snapshot=cache.snapshot, calibration_state='uncalibrated_transfer')
    if dest.exists():
        previous = read_json(dest/'receipt.json')
        if previous['contract'] != receipt or any(content_hash(dest/k)!=v for k,v in previous['outputs'].items()):
            raise ValueError('incompatible saved predictions')
        return
    start = time.monotonic()
    if bundle.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    observations, native, controlled, checks = {}, {}, {}, []
    with inference_guard(), torch.inference_mode():
        try:
            actual = estimate_floor(manifest, bundle, {'inference_mode':'strict'}, cache)
        except ValueError as err:
            if str(err) != 'frontend/pair model contract mismatch':
                raise
            compatibility = {'status':'contract_mismatch','reason':str(err)}
        else:
            compatibility = {'status':actual['status'], 'used_edges':len(actual['pose_graph']['accepted_edges'])}
        for obs in manifest['observations']:
            uid, source = obs['observation_id'], obs['rgb']['relative_path']
            item = dict(observation_id=uid, image_path=source, input_status='missing_prediction',
                        prediction={}, candidates={})
            observations[uid] = item
            if uid not in cache.records:
                continue
            record, arrays = cache.load(uid)
            native[uid] = encode(record, arrays, bundle)
            item.update(input_status='predicted',prediction=record['prediction'])
            item['candidates']['E3_floor'] = native_openings(record['prediction'])
            if paired:
                controlled[uid], boxes = controlled_views(uid, arrays, bundle, models)
                item['candidates'].update(boxes)
            if source in parity:
                ref = parity[source]
                if record['image_sha256'] != ref['image_sha256'] or content_hash(ref['file']) != ref['feature_sha256']:
                    raise ValueError('independent replay image or feature mismatch')
                with np.load(ref['file'], allow_pickle=False) as features:
                    checks.append(independent_check(uid,source,features,record['prediction'],*models[2]['E3'],bundle.device))
        pairs = []
        for aid,bid in combinations(ids,2):
            a,b=observations[aid],observations[bid]
            row = predict_exploratory_pair(a,b,native.get(aid),native.get(bid),bundle)
            if row['numerical_status']=='assigned':
                va,vb=native[aid],native[bid]
                result=dict(indices_a=torch.where(va.valid)[0],indices_b=torch.where(vb.valid)[0],
                            scores=torch.tensor(row['scores']))
                row['rankings']=fixed_candidate_rankings(va,vb,result,a,b)
            if paired and aid in controlled and bid in controlled:
                row['common_A']={name:common_pair(controlled[aid][name], controlled[bid][name], bundle)
                                 for name in ('E2','E3')}
            pairs.append(row)
    if bundle.device.startswith('cuda'):
        torch.cuda.synchronize()
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work=Path(tmp)/'floor'
        write_jsonl(work/'observations.jsonl', observations.values())
        write_jsonl(work/'pairs.jsonl', pairs)
        write_json_atomic(work/'parity.json', checks)
        outputs={k:content_hash(work/k) for k in ('observations.jsonl','pairs.jsonl','parity.json')}
        write_json_atomic(work/'receipt.json',dict(contract=receipt,outputs=outputs,native_strict=compatibility,
            observations=len(ids),pairs=len(pairs),seconds=time.monotonic()-start,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if bundle.device.startswith('cuda') else None))
        work.rename(dest)
    print(floor['role'],floor['house_id'],len(ids),len(pairs),'pairs',flush=True)


def run(root, role, device):
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    protocol = read_json(root/'cohort.json')
    rows=[r for r in protocol['floors'] if r['role']==role]
    if not rows:
        raise ValueError('no planned floors')
    cache=FrozenOpeningCache(root/(role+'_cache'))
    bundle=FloorModelBundle({'pair_checkpoint':str(MATCHER)},device)
    cfg=read_json('configs/controlled_floor_frontend_e3.json')
    if cache.cache.contract['models']['opening_weights_sha256'] != content_hash(cfg['opening_checkpoint']) or (
        cache.cache.contract['settings']['controlled_workpoints'] != content_hash(cfg['prediction']['controlled_workpoints']) or
        cache.cache.contract['settings']['candidate_budget'] != 'high_recall'):
        raise ValueError('expected native E3 high-recall cache')
    paired=role=='development'
    models=heads(cache,device) if paired else None
    frozen=read_json(STUDY/'frozen/seed123/summary.json')
    if frozen['matcher_sha256']!=content_hash(MATCHER):
        raise ValueError('R04 baseline changed')
    parity={}
    if paired:
        for row in read_json(STUDY/'cache/index.json')['items']:
            if row['status']=='ok':
                parity[row['pano_id']]=dict(row,file=STUDY/'cache'/row['feature_file'])
    paths=[Path(__file__),MATCHER,Path('configs/controlled_floor_frontend_e3.json'),
           Path('portallayout/geometry/exploratory_floor_pose.py'),Path('portallayout/models/opening_pair_matcher.py'),
           Path('portallayout/utils/opening_representation_adapter.py'),Path('portallayout/models/opening_representation.py'),
           Path('portallayout/engine/floor_layout_pipeline.py'),Path('portallayout/geometry/joint_layout.py')]
    if paired:
        paths += [AUX,CONTROL/'workpoints/A_initial.json',STUDY/'cache/index.json']
        for name in ('E2','E3'):
            paths += [CONTROL/'training'/(name+'_seed123')/'best_recall.pt',CONTROL/'workpoints'/(name+'_seed123.json')]
    contract=dict(role=role, device=device, weights_and_sources={str(p):content_hash(p) for p in paths},
        training_frontend=bundle.pair_state['training_contract']['source_contract'], actual_frontend=cache.fingerprint,
        snapshot=cache.snapshot,cohort_sha256=content_hash(root/'cohort.json'),ground_truth_read=False,
        common_auxiliary='A' if paired else None, operational_auxiliary='E3',floor_threshold_diagnostic=.5)
    if role=='audit':
        from tools.review_floor_feasibility import verified_lock
        contract['calibration_lock']=verified_lock(root)['fingerprint']
    out=root/'predictions'/role
    freeze(out/'contract.json',contract)
    for floor in rows:
        predict_floor(floor,cache,bundle,models,paired,parity,fingerprint(contract),out/floor['floor_uid'])
    cache.check_unchanged()
    freeze(out/'barrier.json',dict(contract=fingerprint(contract),receipts={
        r['floor_uid']:content_hash(out/r['floor_uid']/'receipt.json') for r in rows}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--role',choices=('development','calibration','audit'),required=True)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    run(a.root,a.role,a.device)
