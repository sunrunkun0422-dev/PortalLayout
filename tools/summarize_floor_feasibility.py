"""Aggregate measured denominators and paired house-level differences from offline floor evaluations."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from portallayout.evaluation.floor_metrics import aggregate_metrics, statistics
from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.utils.room_feature_cache import content_hash, write_json_atomic
from tools.prepare_floor_feasibility import STUDY


def paired_ratio_ci(house_counts, seed=123):
    # Columns: numerator/denominator for the intervention and the control on each sampled house.
    data = np.asarray(house_counts,float).reshape(-1,4)
    if not len(data): return dict(houses=0,difference=None,ci95=None)
    def difference(s):
        return s[...,0]/s[...,1]-s[...,2]/s[...,3]
    sums=data.sum(axis=0)
    draws=data[np.random.default_rng(seed).integers(len(data),size=(2000,len(data)))].sum(axis=1)
    valid=draws[(draws[:,1]>0)&(draws[:,3]>0)]
    return dict(houses=len(data),difference=float(difference(sums)) if min(sums[1],sums[3])>0 else None,
        ci95=np.percentile(difference(valid),[2.5,97.5]).tolist() if len(valid) else None,valid_bootstraps=len(valid),
        draws=2000,seed=seed)


def single_table(rows):
    result={}
    for method in sorted({m for row in rows for m in row['methods']}):
        valid=[r for r in rows if method in r['methods']]
        gt=sum((Counter(r['gt']) for r in valid),Counter())
        table={}
        for t in ('0.5','0.7'):
            points=[r['methods'][method]['thresholds'][t] for r in valid]
            hits=sum((Counter(p['hits']) for p in points),Counter())
            table[t]=dict(gt=dict(gt),hits=dict(hits),
                endpoint_height_error=statistics([v for p in points for v in p['endpoint_errors_height_units']]))
        result[method]=dict(images=len(valid),missing=len(rows)-len(valid),candidates=sum(r['methods'][method]['candidates'] for r in valid),
            mapped=sum(r['methods'][method]['mapped'] for r in valid),thresholds=table)
    return result


def pair_table(rows,method,t):
    positives=[p for p in rows if p['proxy']=='positive']
    negative=[p for p in rows if p['proxy']=='negative']
    def value(p): return p['ranking_zero_threshold'][method][t]
    present=lambda p:value(p)['status'] in ('assigned','no_candidates')
    pos=[p for p in positives if present(p)]
    neg=[p for p in negative if present(p)]
    entered=[p for p in pos if value(p)['entered']]
    ranks={}
    for ranking in ('matcher','cosine','width_ratio'):
        eligible=[p for p in entered if ranking in value(p)['ranking_hit']]
        ranks[ranking]=dict(correct=sum(value(p)['ranking_hit'][ranking] for p in eligible),scorable=len(eligible),entered=len(entered))
    return dict(pairs=len(rows),statuses=dict(Counter(value(p)['status'] for p in rows)),
        positive_catalog=len(positives),positive_available=len(pos),entered=len(entered),
        top1_hit=sum(value(p)['top1_hit'] for p in pos),any_hit=sum(value(p)['any_hit'] for p in pos),
        positives_no_mutual=sum(not value(p)['matched'] for p in pos),
        negative_catalog=len(negative),negative_available=len(neg),negative_accepted=sum(value(p)['matched'] for p in neg),
        forced_ranking_on_entered=ranks)


def pose_table(rows):
    result={}
    for key in ('gt_endpoints_known_link','gt_endpoints_local_choice','predicted_endpoints_known_link',
                'predicted_endpoints_local_choice','predicted_match_candidates',
                'predicted_usable_candidates','selected'):
        values=[p['pose'][key] for p in rows]
        result[key]=dict(pairs=len(values),has_candidate=sum(v['candidates']>0 for v in values),
            metric_known=sum(v['metric_hit'] is not None for v in values),metric_hit=sum(v['metric_hit'] is True for v in values),
            normalized=dict(Counter(v['normalized'] for v in values)),
            hypotheses=sum(v['candidates'] for v in values))
    return result


def summarize(root,role,floors):
    from tools.evaluate_floor_feasibility import MODES
    from portallayout.evaluation.floor_feasibility import grade_floor
    from portallayout.evaluation.floor_metrics import load_floor_ground_truth
    path=root/'evaluation'/role
    singles,pairs,parity,room_rows=[],[],[],[]
    floor_rows=defaultdict(list)
    verdicts,by_house,perf=[],{},[]
    reviews,reviewed_grades={},{}
    if role=='audit':
        from tools.review_floor_feasibility import verified_floor_reviews
        reviews=verified_floor_reviews(root)
    for f in floors:
        uid=f['floor_uid']
        d=path/uid
        r=read_json(d/'receipt.json')
        labels=Path(f['dataset'])/'labels'/uid
        if any(content_hash(labels/k)!=v for k,v in r['gt_files'].items()):
            raise ValueError('offline floor annotations changed since scoring')
        if uid in reviews:
            gt=load_floor_ground_truth(f['dataset'],uid)
            inventory=read_json(Path(f['dataset'])/'labels'/uid/'floor_gt.json')
            reviewed_grades[uid]={}
            for name,control in r['comparisons'].items():
                control['grade']=grade_floor(read_json(d/name/'layout.json'),gt,read_json(d/name/'metrics.json'),
                                              inventory,reviews[uid])
                reviewed_grades[uid][name]=control['grade']
        s=read_jsonl(d/'single.jsonl')
        p=read_jsonl(d/'pairs.jsonl')
        for name in MODES:
            if (d/name/'metrics.json').is_file():
                floor_rows[name].append(read_json(d/name/'metrics.json'))
        singles.extend(s)
        pairs.extend(p)
        room_rows.extend(read_jsonl(d/'room_comparison.jsonl'))
        src=root/'predictions'/role/uid
        parity.extend(read_json(src/'parity.json'))
        perf.append(read_json(src/'receipt.json'))
        verdicts.append(r)
        by_house[f['house_id']]=(s,p)
    methods=list(pairs[0]['ranking_zero_threshold'])
    pair_results={m:{t:pair_table(pairs,m,t) for t in ('0.5','0.7')} for m in methods}
    res=dict(role=role,planned_floors=len(floors),images=len(singles),pairs=len(pairs),floor_outcomes_source='exploratory',
        single=single_table(singles),unprojectable_single_instances=sum(r['unprojectable_instances'] for r in singles),
        local_shape={k:statistics([v['layout_iou'][k] for v in singles if v['layout_iou'][k] is not None])
                     for k in ('enclosed','extended')},proxy_labels=dict(Counter(p['proxy'] for p in pairs)),
        pairs_by_method=pair_results,scope=dict(Counter(p['scope'] for p in pairs)),
        pose_cross_proxy=pose_table([p for p in pairs if p['proxy']=='positive']),
        pose_same_room_with_proxy_link=pose_table([p for p in pairs if p['proxy']=='same_room' and p['n_links']]),
        pose_all=pose_table(pairs),
        floor_metrics={m:aggregate_metrics(v) for m,v in floor_rows.items()},
        strict_status=dict(Counter(r['native_strict']['status'] for r in perf)),
        native_parity=dict(images=len(parity),identical_candidate_ids=sum(r['same_candidate_ids'] for r in parity),
            mismatched_endpoint_status=sum(r['endpoint_status_mismatches'] for r in parity),
            max_interval_delta_turns=max((r['max_interval_delta_turns'] for r in parity if r['max_interval_delta_turns'] is not None),default=None),
            max_endpoint_delta_height_units=max((r['max_endpoint_delta_height_units'] for r in parity if r['max_endpoint_delta_height_units'] is not None),default=None)),
        resources=dict(pair_prediction_wall_seconds_by_floor=[r['seconds'] for r in perf],
            pair_prediction_peak_gpu_MiB=max((r['peak_allocated_MiB'] or 0 for r in perf),default=None),
            offline_seconds_by_floor=[r['seconds'] for r in verdicts]),
        floor_comparisons={},house_bootstrap={})
    for n in ('all_forest','all_robust','one_per_room_robust'):
        v=[r['comparisons'][n] for r in verdicts]
        res['floor_comparisons'][n]=dict(grades=dict(Counter(x['grade']['status'] for x in v)),
            grade_reasons=dict(Counter(k for x in v for k in x['grade']['reasons'])),
            grouping={k:sum(x['grouping'][k] for x in v) for k in ('tp','fp','fn','evaluated_pairs')},
            main_members=sum(max(x['components'],default=0) for x in v),views=sum(x['views'] for x in v),
            rooms_recovered=sum(x['grade'].get('matched_rooms') or 0 for x in v),
            rooms_in_multiroom_floors=sum(x['grade'].get('target_rooms',0) for x in v),
            correct_cross_pose_edges=sum(x['correct_cross_pose_edges'] for x in v),
            correct_room_connections=sum(x['correct_room_connections'] for x in v),
            used_pose_edges=sum(x['used_pose_edges'] for x in v),proposed_pose_edges=sum(x['proposed_pose_edges'] for x in v))
    # Compare the same rooms with usable representative and union estimates under exact poses and identities.
    by_room=defaultdict(dict)
    for r in room_rows: by_room[r['room_id']][r['mode']]=r
    paired=[r for r in by_room.values() if r['representative']['iou'] is not None and r['union']['iou'] is not None]
    res['oracle_room_comparison']=dict(rooms_catalog=len(by_room),common=len(paired),
        multi_view_common=sum(r['union']['usable_views']>1 for r in paired),
        metrics={mode:{key:statistics([r[mode][key] for r in paired]) for key in ('iou','outside_area_over_gt')}
                 for mode in ('representative','union')},
        union_higher=sum(r['union']['iou']>r['representative']['iou']+1e-9 for r in paired),
        union_lower=sum(r['union']['iou']<r['representative']['iou']-1e-9 for r in paired))
    res['annotated_rooms']=sum(r['rooms'] for r in verdicts)
    res['reviewed_floor_inventories']=len(reviews)
    if reviewed_grades: write_json_atomic(path/'human_grades.json',reviewed_grades)
    res['coordinate_checks']=dict(instances=sum(r['coordinate_audit']['real_projection_checks'] for r in verdicts),
        max_local_to_floor_error=max(r['coordinate_audit']['coordinate_projection_max_error'] for r in verdicts),
        max_projection_delta_turns=max(r['coordinate_audit']['panorama_projection_max_error'] for r in verdicts))
    res['floor_threshold']=dict(value=.5,cross_positive=sum(p['proxy']=='positive' for p in pairs),
        cross_positive_match_attempts=sum(p['matches_at_floor_threshold']>0 and p['proxy']=='positive' for p in pairs),
        certified_proxy_negatives=sum(p['proxy']=='negative' for p in pairs),
        negative_accepted=sum(p['matches_at_floor_threshold']>0 and p['proxy']=='negative' for p in pairs))
    res['closed_door_state']='unreviewed_source_annotations_include_doors_of_unknown_state'
    historical_development=role=='development' and read_json(root/'cohort.json').get('development_reference','R01')=='R01'
    if historical_development:
        original=read_jsonl(STUDY/'review/pairs.jsonl')
        excluded=set(read_json(STUDY/'geometry_20261123/summary.json')['excluded_pair_ids'])
        matched={}
        for f in floors:
            uid=f['floor_uid']
            lookup={o['observation_id']:o['image_path'] for o in read_jsonl(root/'predictions'/role/uid/'observations.jsonl')}
            _,house_pairs=by_house[f['house_id']]
            for row in house_pairs:
                key=tuple(sorted((lookup[row['observation_a']],lookup[row['observation_b']])))
                matched[key]=row
        subsets={name:[matched[tuple(sorted((v['pano_a'],v['pano_b'])))] for v in original if
                       name=='all_60' or v['pair_id'] not in excluded] for name in ('all_60','historical_common_57')}
        res['development_review_sample']={name:{m:pair_table(rows,m,'0.5') for m in methods} for name,rows in subsets.items()}
    if 'E2' in methods and 'E3' in methods:
        for key in ('entered','top1_hit','any_hit','negative_accepted'):
            denom='negative_available' if key=='negative_accepted' else 'positive_available'
            counts=[]
            for _,p in by_house.values():
                a,b=(pair_table(p,m,'0.5') for m in ('E3','E2'))
                counts.append([a[key],a[denom],b[key],b[denom]])
            res['house_bootstrap']['common_A_E3_minus_E2_'+key]=paired_ratio_ci(counts)
    if historical_development:
        e2=read_json(root/'e2_replay/summary.json')
        reference=read_json(STUDY/'assignment_20261123/summary.json')
        res['e2_replay']=dict(all_replay_results_equal=e2['results']==reference['results'],
            seed123=next(r for r in e2['results'] if r['seed']==123 and r['method']=='E2_high_recall' and r['mode']=='one_to_one'))
    for control,change,key in [('one_per_room_robust','all_robust','overall_iou'),('all_forest','all_robust','overall_iou'),
                               ('oracle_representative','oracle_union','overall_iou')]:
        a={r['house_id']:r['metrics'][key] for r in floor_rows[change]}
        b={r['house_id']:r['metrics'][key] for r in floor_rows[control]}
        counts=[[a[h],1,b[h],1] for h in sorted(a.keys() & b.keys()) if a[h] is not None and b[h] is not None]
        res['house_bootstrap'][change+'_minus_'+control+'_'+key]=paired_ratio_ci(counts)
    write_json_atomic(path/'summary.json',res)
    return res
