"""Offline attribution and whole-floor grading for frozen panorama predictions."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from shapely.ops import unary_union

from portallayout.datasets.floor_auxiliary_supervision import pose_target
from portallayout.evaluation.floor_metrics import counts, maximum_cardinality_matching
from portallayout.evaluation.pose_candidate_audit import normalized_endpoints
from portallayout.geometry.floor_geometry import geojson, observation_polygon, polygon, transform_shape
from portallayout.geometry.joint_layout import generate_opening_pose_hypotheses
from portallayout.opening_benchmark.circular import CircularInterval
from portallayout.opening_benchmark.metrics import instance_assignment


def local_targets(annotation):
    instances, unresolved = {}, []
    for obj in annotation['interfaces_by_layout']['layout_raw']:
        if obj['kind'] not in ('door', 'opening'):
            continue
        uid = obj['interface_observation_id']
        try:
            p = obj['projection']
            start, width = p['start_u'], p['length_u']
            if not 0 < width < 1:
                raise ValueError('nonprojectable interval')
            interval = CircularInterval(start, (start+width)%1.)
        except (TypeError, ValueError, KeyError):
            unresolved.append(uid)
            continue
        try:
            ends=normalized_endpoints(annotation,obj)
            if ends.shape!=(2,2) or not np.isfinite(ends).all(): ends=None
        except (TypeError,ValueError,KeyError):
            ends=None
        instances[uid]=dict(instance_id=uid,category=obj['kind'],**interval.as_dict(),endpoints=ends)
    return instances, unresolved


def shape_iou(a, b):
    return a.intersection(b).area / a.union(b).area if a is not None and b is not None else None


def local_scores(obs, ann):
    instances, unresolved = local_targets(ann)
    row = dict(observation_id=obs['observation_id'], input_status=obs['input_status'],
               unprojectable_instances=len(unresolved), gt=Counter(x['category'] for x in instances.values()),
               layout_iou={}, methods={})
    maps = {}
    for branch, family in [('enclosed','layout_raw'),('extended','layout_visible')]:
        raw = ann['layouts'].get(family) or {}
        vertices = raw.get('vertices')
        height = 1. if ann['coordinate_spec'].get('camera_height_normalized_to_one_by_source') else ann['camera_height_annotation']
        true_shape = polygon(np.array(vertices)*[-1.,1.]/height) if vertices and height else None
        predicted = obs['prediction'].get('geometry',{}).get(branch,{})
        pred_shape = polygon(predicted['polygon_local']) if predicted.get('valid') else None
        row['layout_iou'][branch] = shape_iou(true_shape,pred_shape)
    for name, boxes in obs['candidates'].items():
        by_id = {b['candidate_id']:b for b in boxes}
        stats = dict(candidates=len(boxes), mapped=sum(b['endpoints_local'] is not None for b in boxes), thresholds={})
        for threshold in (.5,.7):
            matches = instance_assignment(list(instances.values()),boxes,threshold)
            mapping = {m['instance_id']:m['candidate_id'] for m in matches}
            maps[(name,threshold)] = mapping
            errors = []
            for gt_id, cand_id in mapping.items():
                ends = by_id[cand_id]['endpoints_local']
                true = instances[gt_id]['endpoints']
                if ends is not None and true is not None:
                    errors.append(float(min(np.linalg.norm(np.asarray(ends)-true[::o],axis=1).max() for o in (1,-1))))
            stats['thresholds'][str(threshold)]=dict(hits=Counter(m['gt_category'] for m in matches),
                endpoint_errors_height_units=errors, matched_endpoints=len(errors))
        row['methods'][name]=stats
    return row,maps,instances


def usable_links(fp):
    return [(l['source_interface_a'],l['source_interface_b'],l['side_relation'])
            for l in fp['portal_correspondences'] if l['type'] in ('door','opening')]


def physical_label(fp, links):
    if not fp['supervision_masks']['room_membership']:
        return 'room_unconfirmed'
    if fp['same_room_gt']:
        return 'same_room'
    if links:
        return 'positive'
    return 'negative' if fp['physical_portal_label']=='no_shared' and fp['evidence'] else 'unknown'


def pair_scores(raw, links, maps_a, maps_b, method, threshold):
    decision = raw if method=='E3_floor' else raw.get('common_A',{}).get(method,{})
    status = decision.get('numerical_status','missing_prediction')
    a, b = maps_a.get((method,threshold),{}), maps_b.get((method,threshold),{})
    targets = {(a[i],b[j]) for i,j,_ in links if i in a and j in b}
    matches = sorted(decision.get('matches',[]),key=lambda m:-m['confidence'])
    chosen = [(m['candidate_id_a'],m['candidate_id_b']) for m in matches]
    hits = {k:(v['candidate_a'],v['candidate_b']) in targets for k,v in decision.get('rankings',{}).items()}
    return dict(status=status, entered=bool(targets), matched=bool(matches), top1_hit=bool(chosen and chosen[0] in targets),
                any_hit=bool(targets.intersection(chosen)), ranking_hit=hits,
                target_cells=[list(c) for c in sorted(targets)])


def generate_for_links(links, endpoints_a, endpoints_b):
    transforms = []
    for i,j,_ in links:
        a,b = endpoints_a.get(i),endpoints_b.get(j)
        if a is None or b is None:
            continue
        try:
            hs=generate_opening_pose_hypotheses(a,b)['hypotheses']
        except ValueError:
            continue
        transforms.extend(h['T_B_to_A'] for h in hs)
    return transforms


def local_geometry_choice(links,endpoints_a,endpoints_b,view_a,view_b):
    """Offline known-link ablation. Resolve endpoint order with prediction-only local geometry."""
    from portallayout.geometry.exploratory_floor_pose import geometry_cost
    best=None
    for i,j,side in links:
        transforms=generate_for_links([(i,j,side)],endpoints_a,endpoints_b)
        for order,t in enumerate(transforms):
            scale=np.linalg.norm(np.asarray(t)[:2,0])
            if not .5<=scale<=2.: continue
            cost=geometry_cost(view_a,view_b,np.asarray(t),{'endpoints_local':endpoints_a[i]},
                               {'endpoints_local':endpoints_b[j]})
            key=(cost['cost'],i,j,order)
            if cost['valid'] and (best is None or key<best[0]):
                best=(key,t)
    return [best[1]] if best is not None else []


def pose_stage(transforms, ga, gb, scale):
    from portallayout.geometry.floor_geometry import parameters
    result=dict(candidates=len(transforms), normalized='unknown', metric_hit=None, errors=[])
    if not (ga['pose_valid'] and gb['pose_valid']):
        return result
    a=np.asarray(ga['pose'])
    truth=np.linalg.inv(a) @ np.asarray(gb['pose'])
    labels=[]
    for t in transforms:
        label,err=pose_target(t,truth)
        labels.append(label)
        if 'rotation_degrees' not in err:
            continue
        meters=None if scale is None else err['forward_translation_height_units']*scale*np.exp(parameters(a)[3])
        result['errors'].append(dict(translation_m=meters, rotation_deg=err['rotation_degrees'],
            scale_relative_symmetric=err['relative_scale_error'],
            correct_50cm_10deg=None if meters is None else bool(meters<=.5 and err['rotation_degrees']<=10.)))
    result['normalized']=('success' if 1 in labels else 'unknown' if -1 in labels else
                          'wrong' if transforms else 'no_candidate')
    if scale is not None:
        result['metric_hit']=any(e['correct_50cm_10deg'] for e in result['errors'])
    return result


def representatives(ids, annotations):
    groups=defaultdict(list)
    for uid in ids:
        a=annotations[uid]
        if a['membership_status']=='confirmed':
            groups[a['complete_room_uid']].append(uid)
    return {room:min(members,key=lambda u:(not annotations[u]['is_primary'],u)) for room,members in groups.items()}


def oracle_regions(observations, annotations, gt):
    """Hold pose, room identity and observation denominator fixed; vary only region fusion."""
    reps=representatives([o['observation_id'] for o in observations],annotations)
    usable=[o['observation_id'] for o in observations if gt['observations'][o['observation_id']]['pose_valid']
            and annotations[o['observation_id']]['membership_status']=='confirmed']
    if not usable:
        return {},[]
    anchor=min(usable)
    cid='oracle_'+anchor
    inv=np.linalg.inv(gt['observations'][anchor]['pose'])
    shapes=defaultdict(dict)
    nodes, components=[],[dict(component_id=cid,observation_ids=sorted(usable),anchor_id=anchor,edge_quality_sum=0.)]
    for o in observations:
        uid=o['observation_id']
        room=annotations[uid]['complete_room_uid']
        t=inv @ gt['observations'][uid]['pose'] if uid in usable else np.eye(3)
        component=cid if uid in usable else 'unlocalized_'+uid
        if uid not in usable:
            components.append(dict(component_id=component,observation_ids=[uid],anchor_id=uid,edge_quality_sum=0.))
        elif observation_polygon(o) is not None:
            shapes[room][uid]=transform_shape(observation_polygon(o),t)
        nodes.append(dict(observation_id=uid,component_id=component,T_local_to_component=t.tolist(),predicted_room_id=room))
    results={}
    comparisons=[]
    for variant in ('representative','union'):
        rooms=[]
        for room,rep in sorted(reps.items()):
            regions=shapes[room]
            merged=(unary_union(list(regions.values())) if regions else None) if variant=='union' else regions.get(rep)
            rooms.append(dict(room_id=room,component_id=cid,geometry=geojson(merged),
                              observation_ids=sorted(regions)))
            target=polygon(gt['rooms'].get(room))
            placed=transform_shape(merged,gt['observations'][anchor]['pose']) if merged is not None else None
            comparisons.append(dict(room_id=room,mode=variant,representative=rep,usable_views=len(regions),
                iou=shape_iou(placed,target),outside_area_over_gt=(placed.difference(target).area/target.area
                if placed is not None and target is not None else None)))
        results[variant]=dict(floor_uid=gt['floor_uid'],inference_mode='offline_gt_pose_and_membership',
            status='offline_oracle', observation_order=[o['observation_id'] for o in observations],
            observations=nodes,components=components,main_component_id=cid,rooms=rooms,coordinate_spec=dict(units='camera_height_normalized'))
    return results,comparisons


def room_mapping(pred,gt,metrics):
    main=pred['main_component_id']
    rooms=[r for r in pred['rooms'] if r['component_id']==main]
    target_ids=sorted(gt['rooms'])
    n,m=len(rooms),len(target_ids)
    overlap=np.zeros((n,m))
    if metrics['alignment'] is not None:
        scale=gt['metric_scale'] or 1.
        targets=[transform_shape(polygon(gt['rooms'][k]),np.diag([scale,scale,1.])) for k in target_ids]
        for i,r in enumerate(rooms):
            p=polygon(r['geometry'])
            if p is not None:
                projected=transform_shape(p,metrics['alignment'])
                overlap[i]=[shape_iou(projected,g) for g in targets]
    matches=maximum_cardinality_matching(overlap>=.5,1-overlap)
    return {rooms[i]['room_id']:target_ids[j] for i,j in matches}, n


def grade_floor(pred,gt,metrics,inventory,review=None):
    """Three-valued whole-floor verdict with the actual evaluator's single-anchor frame."""
    room_ids={r['room_uid'] for r in inventory['complete_rooms']}
    if review is not None and review['inventory_status']!='confirmed':
        return dict(status='indeterminate',reasons=['unconfirmed_reviewed_floor_inventory'],
                    matched_rooms=None,target_rooms=len(room_ids),predicted_rooms_main=metrics['counts']['predicted_rooms_main'])
    if len(room_ids)<2:
        return dict(status='single_room' if room_ids else 'indeterminate',reasons=['room_inventory'])
    matched,n_pred=room_mapping(pred,gt,metrics)
    failed,unknown=[],[]
    if not gt['geometry_valid'] or metrics['alignment'] is None:
        unknown.append('incomplete_geometry_or_alignment')
    elif len(matched)!=len(room_ids) or n_pred!=len(room_ids):
        failed.append('room_bijection_iou_0.5')
    main=pred['main_component_id']
    poses={r['observation_id']:r for r in metrics['pose_errors']}
    anchor=gt['observations'].get(metrics['anchor_id'],{})
    if not anchor.get('membership_confirmed'):
        unknown.append('anchor_membership_unknown')
    for room in sorted(room_ids-{anchor.get('room_id')}):
        obs=[o for o in pred['observations'] if gt['observations'][o['observation_id']]['room_id']==room]
        valid=[o for o in obs if gt['observations'][o['observation_id']]['pose_valid']
               and gt['observations'][o['observation_id']]['membership_confirmed']]
        if not valid or not gt['metric_scale'] or metrics['alignment'] is None:
            unknown.append('room_pose_unavailable')
        elif not any(o['component_id']==main and poses.get(o['observation_id'],{}).get('correct') and
                     matched.get(o['predicted_room_id'])==room for o in valid):
            if len(valid)==len(obs) and gt['geometry_valid']:
                failed.append('room_without_correctly_localized_view')
            else:
                unknown.append('incomplete_room_pose_evidence')
    pred_edges={tuple(sorted((matched[e['room_a']],matched[e['room_b']]))) for e in
        pred['adjacency']['room_connections'] if e['direct_adjacency'] and e['room_a'] in matched and e['room_b'] in matched}
    if review is None:
        unknown.append('floor_adjacency_not_reviewed')
        adjacency=None
    else:
        labels={tuple(sorted(e['room_uids'])):e['label'] for e in review['relations']}
        yes={e for e,label in labels.items() if label=='direct'}
        no={e for e,label in labels.items() if label=='not_direct'}
        adjacency=dict(tp=len(pred_edges & yes),fp=len(pred_edges & no),fn=len(yes-pred_edges),
                       unreviewed_predictions=len(pred_edges-yes-no))
        if pred_edges & no or (gt['geometry_valid'] and yes-pred_edges):
            failed.append('incorrect_direct_adjacency')
        if review['inventory_status']!='confirmed' or set(labels)!=set(combinations(sorted(room_ids),2)) or any(
                label=='unknown' for label in labels.values()):
            unknown.append('incomplete_floor_review')
    return dict(status='failed' if failed else 'indeterminate' if unknown else 'complete',
                reasons=sorted(set(failed+unknown)),matched_rooms=len(matched),target_rooms=len(room_ids),
                predicted_rooms_main=n_pred,adjacency=adjacency)


def grouping_counts(pred,gt):
    groups={o['observation_id']:o['predicted_room_id'] for o in pred['observations']}
    valid=[u for u in groups if gt['observations'][u]['membership_confirmed']]
    known=predicted=correct=0
    for a,b in combinations(valid,2):
        same=gt['observations'][a]['room_id']==gt['observations'][b]['room_id']
        together=groups[a]==groups[b]
        known+=same
        predicted+=together
        correct+=same and together
    return dict(**counts(correct,predicted,known),evaluated_pairs=len(valid)*(len(valid)-1)//2)
