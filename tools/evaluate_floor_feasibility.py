"""Offline attribution on complete, immutable, prediction-only floor runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from portallayout.datasets.zind_floor_dataset import iter_floor_pairs
from portallayout.engine.opening_pair_pipeline import connected_components
from portallayout.evaluation.floor_feasibility import (generate_for_links, grade_floor, grouping_counts,
    local_geometry_choice, local_scores, oracle_regions, pair_scores, physical_label, pose_stage, representatives, usable_links)
from portallayout.evaluation.floor_metrics import evaluate_floor
from portallayout.geometry.exploratory_floor_pose import geometric_room_relationships, select_exploratory_poses
from portallayout.geometry.floor_assembly import assemble_floor, pair_edges
from portallayout.geometry.floor_geometry import local_scale
from portallayout.geometry.floor_pose_graph import PoseGraphConfig, optimize_floor_graph
from portallayout.opening_benchmark.io import read_json, read_jsonl, write_jsonl
from portallayout.utils.room_feature_cache import content_hash, fingerprint, write_json_atomic
from portallayout.visualization.floor_layout import render_evaluated_floor
from tools.prepare_floor_feasibility import DEFAULT

MODES = ('all_forest','all_robust','one_per_room_robust','oracle_representative','oracle_union')
DIAGNOSTIC_MATCH_THRESHOLD = .5


def prediction_barrier(root, role):
    path = root/'predictions'/role
    barrier = read_json(path/'barrier.json')
    contract = read_json(path/'contract.json')
    planned = [f for f in read_json(root/'cohort.json')['floors'] if f['role']==role]
    if (contract['cohort_sha256'] != content_hash(root/'cohort.json') or
        barrier['contract'] != fingerprint(contract) or set(barrier['receipts']) != {f['floor_uid'] for f in planned}):
        raise ValueError('prediction barrier or cohort mismatch')
    for floor in planned:
        folder = path/floor['floor_uid']
        receipt = read_json(folder/'receipt.json')
        if (content_hash(folder/'receipt.json') != barrier['receipts'][floor['floor_uid']] or
            receipt['contract']['config'] != barrier['contract'] or
            any(content_hash(folder/k) != v for k,v in receipt['outputs'].items())):
            raise ValueError('saved prediction files changed')
    return planned, barrier


def selected_pairs(raw_pairs, observations):
    # The selector needs its full pose lattice, but not dense assignment matrices or experimental controls.
    fields = ('pair_id','observation_a','observation_b','match_status','numerical_status','pose_status',
              'calibrated','matches','pose_hypotheses','T_B_to_A','pose_quality','assembly_status',
              'reason_codes','confidence_source')
    inputs = [{k:p[k] for k in fields} for p in raw_pairs]
    return select_exploratory_poses(inputs,observations,DIAGNOSTIC_MATCH_THRESHOLD,PoseGraphConfig())


def reconstruct(observations, pairs, uid, mode):
    config = PoseGraphConfig(mode=mode,sparse_jacobian=True)
    ids = [o['observation_id'] for o in observations]
    edges = pair_edges(pairs,'exploratory')
    graph = optimize_floor_graph(ids,edges,{o['observation_id']:local_scale(o) for o in observations},config)
    relations = geometric_room_relationships(observations,graph)
    return assemble_floor(observations,pairs,dict(floor_uid=uid,inference_mode='exploratory',room_fusion=True,
        room_relationships=relations,room_threshold=1.,_precomputed_graph=graph,pose_graph=asdict(config)))


def attribute(floor, raw_pairs, chosen, annotations, observations, gt, dest):
    gt_ends, estimated, maps, singles = {}, {}, {}, []
    views={o['observation_id']:o for o in observations}
    for o in observations:
        uid = o['observation_id']
        metrics, mapping, instances = local_scores(o, annotations[uid])
        singles.append(metrics)
        maps[uid] = mapping
        gt_ends[uid] = {i:v['endpoints'] for i,v in instances.items()}
        by_id = {v['candidate_id']:v['endpoints_local'] for v in o['candidates'].get('E3_floor',[])}
        estimated[uid] = {i:by_id[c] for i,c in mapping.get(('E3_floor',.5),{}).items()}
    write_jsonl(dest/'single.jsonl',singles)
    base = Path(floor['dataset'])/'labels'/floor['floor_uid']
    labels = {(r['observation_a'],r['observation_b']):r for r in iter_floor_pairs(base,sorted(maps))}
    keys = [(p['observation_a'],p['observation_b']) for p in raw_pairs]
    if len(set(keys))!=len(keys) or set(keys)!=set(labels):
        raise ValueError('all unordered public pairs required')
    methods = ('E3_floor','E2','E3') if floor['role']=='development' else ('E3_floor',)
    selected = {p['pair_id']:p for p in chosen}
    scored = []
    for raw in raw_pairs:
        aid,bid = raw['observation_a'],raw['observation_b']
        fp = labels[(aid,bid)]
        links = usable_links(fp)
        label = physical_label(fp,links)
        ga,gb = gt['observations'][aid],gt['observations'][bid]
        scores = {m:{str(t):pair_scores(raw,links,maps[aid],maps[bid],m,t) for t in (.5,.7)} for m in methods}
        picked = selected[raw['pair_id']]
        actual = {h['hypothesis_id']:h for h in raw['pose_hypotheses']}
        seed = actual.get(picked.get('selected_hypothesis_id'),{}).get('seed_candidate_ids')
        opposite_cells = {(maps[aid].get(('E3_floor',.5),{}).get(i),maps[bid].get(('E3_floor',.5),{}).get(j))
                          for i,j,s in links if s=='opposite_side'}
        alternatives = [h for h in raw['pose_hypotheses'] if h['match_confidence']>=DIAGNOSTIC_MATCH_THRESHOLD]
        stages = dict(gt_endpoints_known_link=generate_for_links(links,gt_ends[aid],gt_ends[bid]),
            predicted_endpoints_known_link=generate_for_links(links,estimated[aid],estimated[bid]),
            gt_endpoints_local_choice=local_geometry_choice(links,gt_ends[aid],gt_ends[bid],views[aid],views[bid]),
            predicted_endpoints_local_choice=local_geometry_choice(links,estimated[aid],estimated[bid],views[aid],views[bid]),
            predicted_match_candidates=[h['T_B_to_A'] for h in alternatives],
            predicted_usable_candidates=[h['T_B_to_A'] for h in alternatives if h['usable']],
            selected=[picked['T_B_to_A']] if picked['T_B_to_A'] is not None else [])
        pose = {k:pose_stage(ts,ga,gb,gt['metric_scale']) for k,ts in stages.items()}
        scored.append(dict(pair_id=raw['pair_id'],observation_a=aid,observation_b=bid,proxy=label,
            scope=fp['relation_scope'],n_links=len(links),ambiguous_links=fp['ambiguous_portal_links'],
            opposite_links=sum(s=='opposite_side' for _,_,s in links),ranking_zero_threshold=scores,pose=pose,
            opposite_candidate_cells=[list(cell) for cell in sorted(c for c in opposite_cells if None not in c)],
            selected_opening_is_opposite_proxy=bool(seed and tuple(seed) in opposite_cells),
            matches_at_floor_threshold=len(picked['matches']),selection_reason=picked.get('selection_reason')))
    write_jsonl(dest/'pairs.jsonl',scored)
    return scored


def persist_prediction(pred, gt, dest):
    result = evaluate_floor(pred,gt)
    dest.mkdir(parents=True,exist_ok=True)
    # The verbose pair lattices and opening features already have an immutable inference receipt.
    kept = ('floor_uid','status','inference_mode','coordinate_spec','observation_order','main_component_id',
            'rooms','components','adjacency')
    saved = {k:pred[k] for k in kept if k in pred}
    saved['observations'] = [{k:o[k] for k in ('observation_id','component_id','predicted_room_id',
                                 'T_local_to_component')} for o in pred['observations']]
    if 'pose_graph' in pred:
        saved['used_edges'] = [e['edge_id'] for e in pred['pose_graph']['accepted_edges']]
    write_json_atomic(dest/'layout.json',saved)
    write_json_atomic(dest/'metrics.json',result)
    render_evaluated_floor(pred,gt,result,dest)
    return result


def evaluate_one(job):
    from portallayout.evaluation.floor_metrics import load_floor_ground_truth
    root,floor,binding,review = job
    uid = floor['floor_uid']
    dest = root/'evaluation'/floor['role']/uid
    if (dest/'receipt.json').exists():
        if read_json(dest/'receipt.json')['binding'] != binding:
            raise ValueError('existing evaluation inputs or implementation changed; use a new evaluation directory')
        return uid
    src = root/'predictions'/floor['role']/uid
    source_obs,raw = read_jsonl(src/'observations.jsonl'), read_jsonl(src/'pairs.jsonl')
    obs = [{k:o[k] for k in ('observation_id','input_status','prediction')} for o in source_obs]
    begun = time.monotonic()
    chosen = selected_pairs(raw,obs)
    base = Path(floor['dataset'])/'labels'/uid
    gt = load_floor_ground_truth(floor['dataset'],uid)
    inventory = read_json(base/'floor_gt.json')
    ann = {o['observation_id']:o for o in read_jsonl(base/'observations_gt.jsonl')}
    if not set(v['observation_id'] for v in obs).issubset(ann):
        raise ValueError('public observations lack annotation inventory')
    from portallayout.evaluation.pose_candidate_audit import audit_floor
    coordinates=audit_floor(gt,ann,[],{},[],[],[])
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)/'data'
        work.mkdir()
        scored = attribute(floor,raw,chosen,ann,source_obs,gt,work)
        cross = {p['pair_id'] for p in scored if p['proxy']=='positive' and
                 p['selected_opening_is_opposite_proxy'] and p['pose']['selected']['metric_hit']}
        representatives_by_room = representatives([o['observation_id'] for o in obs],ann)
        selected_ids = set(representatives_by_room.values())
        reps = [o for o in obs if o['observation_id'] in selected_ids]
        rep_pairs = [p for p in raw if p['observation_a'] in selected_ids and p['observation_b'] in selected_ids]
        alternatives = selected_pairs(rep_pairs,reps)
        verdicts = {}
        for name,views,selected,mode in [('all_forest',obs,chosen,'none'),('all_robust',obs,chosen,'robust'),
                                    ('one_per_room_robust',reps,alternatives,'robust')]:
            t = time.monotonic()
            pred = reconstruct(views,selected,uid,mode)
            metrics = persist_prediction(pred,gt,work/name)
            used = {e['edge_id'] for e in pred['pose_graph']['accepted_edges']}
            if name=='one_per_room_robust':
                # Replaying the selector on the restricted graph can choose the opposite endpoint order.
                cross = set()
                originals = {p['pair_id']:p for p in scored}
                for p in selected:
                    if p['pair_id'] not in used: continue
                    r = originals[p['pair_id']]
                    if r['proxy']!='positive' or not r['opposite_links']: continue
                    a,b = p['observation_a'],p['observation_b']
                    h = next(h for h in p['pose_hypotheses'] if h['hypothesis_id']==p['selected_hypothesis_id'])
                    valid_cells = r['opposite_candidate_cells']
                    if h['seed_candidate_ids'] in valid_cells and pose_stage([p['T_B_to_A']],gt['observations'][a],
                            gt['observations'][b],gt['metric_scale'])['metric_hit']:
                        cross.add(p['pair_id'])
            supported=used & cross
            verdicts[name] = dict(grade=grade_floor(pred,gt,metrics,inventory,review),grouping=grouping_counts(pred,gt),
                correct_cross_pose_edges=len(supported),used_pose_edges=len(used),proposed_pose_edges=len(pair_edges(selected,'exploratory')),
                correct_room_connections=len({tuple(sorted((gt['observations'][p['observation_a']]['room_id'],
                    gt['observations'][p['observation_b']]['room_id']))) for p in selected if p['pair_id'] in supported}),
                components=[len(c['observation_ids']) for c in pred['components']], views=len(views),
                floor_seconds=time.monotonic()-t)
        oracle,comparisons = oracle_regions(obs,ann,gt)
        for mode,pred in oracle.items():
            persist_prediction(pred,gt,work/('oracle_'+mode))
        write_jsonl(work/'room_comparison.jsonl',comparisons)
        graph = {}
        ids = [o['observation_id'] for o in obs]
        for stage in ('gt_endpoints_known_link','predicted_endpoints_known_link','predicted_match_candidates','selected'):
            edges=[(p['observation_a'],p['observation_b']) for p in scored if p['n_links'] and p['pose'][stage]['metric_hit']]
            graph[stage]=[len(c) for c in connected_components(ids,edges)]
        write_json_atomic(work/'receipt.json',dict(binding=binding,house_id=floor['house_id'],floor_uid=uid,
            gt_files={k:content_hash(base/k) for k in ('observations_gt.jsonl','floor_gt.json','portal_links.jsonl')},
            comparisons=verdicts,representatives=representatives_by_room,rooms=len(inventory['complete_rooms']),
            coordinate_audit={k:coordinates[k] for k in ('coordinate_projection_max_error','panorama_projection_max_error','real_projection_checks')},
            proxy_supported_component_sizes=graph,metric_scale_available=gt['metric_scale'] is not None,
            seconds=time.monotonic()-begun))
        work.rename(dest)
    print('evaluated',floor['house_id'],uid,flush=True)
    return uid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--role',choices=('development','audit'),default='development')
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.role=='audit':
        from tools.review_floor_feasibility import verified_lock
        verified_lock(a.root)
    planned,barrier=prediction_barrier(a.root,a.role)
    sources=[Path(__file__),Path('portallayout/evaluation/floor_feasibility.py'),Path('portallayout/evaluation/floor_metrics.py'),
        Path('portallayout/geometry/floor_assembly.py'),Path('portallayout/geometry/floor_pose_graph.py')]
    binding=dict(predictions=barrier, evaluators={str(s):content_hash(s) for s in sources})
    jobs=[(a.root,f,binding,None) for f in planned]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(evaluate_one,jobs))
    from tools.summarize_floor_feasibility import summarize
    summarize(a.root,a.role,planned)


if __name__=='__main__':
    main()
