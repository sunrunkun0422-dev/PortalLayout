import copy
from itertools import combinations

import numpy as np
import pytest

from portallayout.evaluation.floor_feasibility import (generate_for_links, grade_floor, local_targets,
    pair_scores, pose_stage, representatives)
from portallayout.evaluation.floor_metrics import evaluate_floor
from portallayout.opening_benchmark.io import read_json
from portallayout.utils.room_feature_cache import fingerprint
from tools.prepare_floor_adjacency_review import validate_export
from tools.prepare_floor_feasibility import freeze
from tools.review_floor_feasibility import audit_openings, joined_reviews, score_reviewed_pair, verified_lock
from tools.summarize_floor_feasibility import paired_ratio_ci
from tests.test_floor_backend import fixture


def test_complete_room_representative_is_deterministic_across_partial_rooms():
    ann={u:dict(complete_room_uid=r,partial_space_uid=s,is_primary=primary,membership_status=status)
         for u,r,s,primary,status in [('b','1','x',True,'confirmed'),('a','1','y',True,'confirmed'),
                                     ('c','1','y',False,'confirmed'),('d','2','z',False,'confirmed'),
                                     ('e','3','q',True,'unknown')]}
    assert representatives(list(reversed(ann)),ann)=={'1':'a','2':'d'}


def test_unknown_metric_scale_and_missing_candidates_are_distinct():
    end=[[0,1],[1,1]]
    matrices=generate_for_links([('i','j','opposite_side')],{'i':end},{'j':end[::-1]})
    truth=dict(pose_valid=True,pose=np.eye(3))
    assert len(matrices)==2 and pose_stage(matrices,truth,truth,1.)['metric_hit']
    assert pose_stage(matrices,truth,truth,None)['metric_hit'] is None
    assert pose_stage([],truth,truth,1.)['normalized']=='no_candidate'
    assert pose_stage([],truth,dict(pose_valid=False),1.)['metric_hit'] is None


def test_2d_targets_survive_missing_camera_height_and_preserve_the_seam():
    annotation=dict(coordinate_spec={},camera_height_annotation=None,interfaces_by_layout={'layout_raw':[
        dict(kind='door',interface_observation_id='d',projection=dict(start_u=.93,length_u=.15),local_endpoints=None)]})
    instances,unresolved=local_targets(annotation)
    assert not unresolved and instances['d']['endpoints'] is None
    assert instances['d']['u_end']<instances['d']['u_start']


def test_losing_top1_does_not_discard_a_valid_second_mutual_edge():
    matches=[dict(candidate_id_a='wrong',candidate_id_b='other',confidence=.9),
             dict(candidate_id_a='a',candidate_id_b='b',confidence=.7)]
    r=pair_scores(dict(numerical_status='assigned',matches=matches),[('g','h','same_side')],
                  {('E3_floor',.5):{'g':'a'}},{('E3_floor',.5):{'h':'b'}},'E3_floor',.5)
    assert r['entered'] and r['any_hit'] and not r['top1_hit']


def review_example():
    views,obs={},{}
    for path,uid in [('01.jpg','z'),('02.jpg','a')]:
        instances=[dict(instance_id=uid,category='opening',u_start=.1,u_end=.22,review_status='confirmed',
                        visibility='visible')]
        views[path]=dict(pano_id=path,annotation_complete='confirmed',instances=instances)
        boxes=[dict(candidate_id=uid+'1',u_start=.11,u_end=.22),dict(candidate_id=uid+'2',u_start=.5,u_end=.75)]
        obs[path]=dict(observation_id=uid,input_status='predicted',candidates={'E3_floor':boxes})
    pair=dict(pair_id='p',house_id='h',relation_scope='cross_complete_room',review_status='confirmed',
              correspondence_complete=True,pano_a='01.jpg',pano_b='02.jpg',label='positive',
              correspondences=[dict(instance_a='z',instance_b='a',category='opening')])
    raw=dict(observation_a='a',observation_b='z',numerical_status='assigned',matches=[
        dict(candidate_id_a='a2',candidate_id_b='z2',confidence=.9),
        dict(candidate_id_a='a1',candidate_id_b='z1',confidence=.75)])
    return pair,views,obs,raw


def test_review_orientation_all_mutual_edges_and_missed_positive_denominator():
    pair,views,obs,raw=review_example()
    verdict=score_reviewed_pair(pair,views,obs,raw)
    assert verdict['entered_cells']==1 and verdict['positive_cells']==1
    assert [m['target'] for m in verdict['matches']]==[0,1]
    assert verdict['matches'][1]['candidate_a']=='z1'
    obs['02.jpg']['candidates']['E3_floor']=[]
    raw.update(matches=[],numerical_status='no_candidates')
    no=score_reviewed_pair(pair,views,obs,raw)
    assert no['available'] and (no['positive_cells'],no['entered_cells'])==(1,0)
    obs['02.jpg']['input_status']='missing_prediction'
    assert not score_reviewed_pair(pair,views,obs,raw)['available']


def test_unreviewed_and_closed_door_targets_stay_masked():
    pair,views,obs,raw=review_example()
    for v in views.values(): v['instances'][0].update(category='door',door_state='closed')
    pair['correspondences'][0]['category']='door'
    result=score_reviewed_pair(pair,views,obs,raw)
    assert result['positive_cells']==0 and result['matches'][1]['target']==-1
    pair.update(label='unknown',review_status='unknown',correspondences=[],correspondence_complete=False)
    result=score_reviewed_pair(pair,views,obs,raw)
    assert not result['known_negative_pair'] and all(m['target']==-1 for m in result['matches'])


def test_offline_grade_rejects_duplicate_room_unknown_inventory_and_wrong_direct_edge():
    pred,gt,_,_=fixture(2)
    for u,g in gt['observations'].items(): g.update(room_id=u,membership_confirmed=True)
    inventory=dict(complete_rooms=[dict(room_uid=k) for k in gt['rooms']])
    metrics=evaluate_floor(pred,gt)
    assert grade_floor(pred,gt,metrics,inventory)['status']=='indeterminate'
    review=dict(inventory_status='confirmed',relations=[dict(room_uids=['a','b'],label='not_direct')])
    assert grade_floor(pred,gt,metrics,inventory,review)['status']=='complete'
    assert grade_floor(pred,gt,metrics,inventory,dict(review,inventory_status='disputed'))['status']=='indeterminate'
    review['relations'][0]['label']='direct'
    assert grade_floor(pred,gt,metrics,inventory,review)['status']=='failed'
    pred['rooms'].append(dict(pred['rooms'][0],room_id='duplicate'))
    assert 'room_bijection_iou_0.5' in grade_floor(pred,gt,evaluate_floor(pred,gt),inventory)['reasons']


def test_frozen_records_and_complete_review_exports(tmp_path):
    p=tmp_path/'cohort.json'
    freeze(p,{'v':1})
    freeze(p,{'v':1})
    with pytest.raises(ValueError): freeze(p,{'v':2})
    assert read_json(p)=={'v':1}
    with pytest.raises(ValueError): joined_reviews([{'id':'a'}],[],'id')
    with pytest.raises(ValueError): verified_lock(tmp_path)
    from portallayout.utils.room_feature_cache import content_hash
    catalog=dict(cohort=content_hash(p),floors=[dict(uid='f',rooms=[dict(uid=i) for i in 'abc'])])
    freeze(tmp_path/'review/audit_floor/catalog.json',catalog)
    row=dict(floor_uid='f',inventory_status='unknown',
             relations=[dict(room_uids=list(e),label='unknown') for e in combinations('abc',2)])
    document=dict(catalog=fingerprint(catalog),reviewer='fixture',reviewed_at='fixture',floors=[row])
    assert set(validate_export(tmp_path,document))=={'f'}
    invalid=copy.deepcopy(document)
    invalid['floors'][0]['relations'][0]=invalid['floors'][0]['relations'][1]
    with pytest.raises(ValueError): validate_export(tmp_path,invalid)


def test_house_bootstrap_keeps_unavailable_denominators_unknown():
    assert paired_ratio_ci([[0,0,1,2]])['ci95'] is None
    assert paired_ratio_ci([[1,2,0,2],[2,4,0,4]])['ci95']==[.5,.5]
    assert audit_openings([], .95)['house_bootstrap']['precision']['ci95'] is None


def test_calibration_freezes_all_reviewed_matches_and_audit_reuses_threshold(tmp_path,monkeypatch):
    import tools.review_floor_feasibility as review
    from portallayout.utils.room_feature_cache import content_hash
    views=tmp_path/'views.jsonl'
    pairs=tmp_path/'pairs.jsonl'
    views.write_text('{"fixture":"views"}\n')
    pairs.write_text('{"fixture":"pairs"}\n')
    binding=dict(view_exports_sha256=content_hash(views),pair_exports_sha256=content_hash(pairs))
    def exported(root,role,view_file,pair_file):
        rows=[]
        for h in range(5):
            for j in range(5):
                neg=j==4
                edges=[] if neg else [dict(target=1,confidence=.95)]
                rows.append(dict(role=role,pair_id=f'{h}/{j}',house_id=str(h),relationship='cross_room',
                                 review_label='negative' if neg else 'positive',available=True,numerical_status='assigned',
                                 known_negative_pair=neg,positive_cells=int(not neg),entered_cells=int(not neg),matches=edges))
        return rows,binding
    monkeypatch.setattr(review,'score_export',exported)
    monkeypatch.setattr(review,'score_binding',lambda root:{'actual_frontend':'fixture'})
    result=review.review_scores(tmp_path,'calibration',views,pairs)
    assert result['decision']['status']=='calibrated' and result['decision']['cross_room']['accepted_true']==20
    lock=review.verified_lock(tmp_path)
    audited=review.review_scores(tmp_path,'audit',views,pairs)
    assert audited['frozen_overall']['threshold']==lock['decision']['threshold']
    assert audited['frozen_cross_room']['house_bootstrap']['precision']['ci95']==[1.,1.]
    review.review_scores(tmp_path,'calibration',views,pairs)
    (tmp_path/'review/calibration_scored/pair_export.jsonl').write_text('changed')
    with pytest.raises(ValueError): review.verified_lock(tmp_path)
