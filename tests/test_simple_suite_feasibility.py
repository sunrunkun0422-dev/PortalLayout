import numpy as np
import pytest

from portallayout.opening_benchmark.io import write_jsonl
from portallayout.utils.room_feature_cache import write_json_atomic
from tools.cache_floor_feasibility import run as cache_role
from tools.prepare_simple_suite_feasibility import (REGULAR, ROLES, STRICT, VERTICAL_SPACE, WHOLE,
                                                   allocate, choose_houses, classify_outline, describe_room,
                                                   low_corner_floor, stratum)
from tools.review_floor_feasibility import review_source

RECT=[[0,0],[1,0],[2,0],[2,1],[0,1]]
ELBOW=[[0,0],[3,0],[3,1],[1,1],[1,3],[0,3]]


@pytest.mark.parametrize('vertices,expected',[(RECT,4),(ELBOW,6)])
def test_regular_shape_uses_real_turns_in_any_camera_frame(vertices,expected):
    theta=.42
    rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    moved=7.3*np.asarray(vertices) @ rotation + [-12,4]
    for xy in (vertices,moved,np.roll(moved[::-1],1,axis=0)):
        assert classify_outline({'vertices':xy})==dict(corners=expected,regular=True)
    assert classify_outline({'vertices':[[0,0],[2,0],[3,2],[0,2]]})['regular'] is False
    assert classify_outline({'vertices':[[0,0],[1,1],[0,1],[1,0]]}) is None


def room_fixture():
    view=dict(layout_complete={'vertices':RECT,'internal':[]},is_ceiling_flat=True,is_inside=True)
    partials={'partial_room_01':{'pano_0':view,'pano_1':view}}
    prefix='0000_floor_01_complete_room_03_partial_room_01_'
    return partials,{prefix+'pano_0':True,prefix+'pano_1':False}


def test_complex_secondary_panorama_is_counted_even_in_a_regular_room():
    p,labels=room_fixture()
    def measure(): return describe_room('0000','floor_01','complete_room_03',p,labels)
    data=measure()
    assert data['views']==2 and not data['missing'] and data['complex_reasons']==[] and data['occluded_views']==1
    labels.clear()
    assert 'occlusion_label' in measure()['missing']
    p['partial_room_02']={'pano_2':dict(layout_complete={'vertices':RECT,'internal':[[1,2]]},is_ceiling_flat=False)}
    assert set(measure()['complex_reasons'])=={'merged_partial_spaces','nonflat_ceiling','interior_obstruction'}


def make_floor(h='0001',name=STRICT):
    exception=name==WHOLE
    return dict(house_id=h,floor_id='floor_01',split='train',views=4,rooms=2,unknown_rooms=0,
                metric_valid=True,annotated_floors_in_house=1 if exception else 2,
                structural_complex_rooms=int(exception),affected_rooms=int(name!=STRICT),
                rooms_with_occlusion=int(name!=STRICT),occluded_views=int(name!=STRICT),
                details=[dict(complex_reasons=['merged_partial_spaces'] if exception else [],
                              parts=3 if exception else 1,max_corners=12 if exception else 4,occluded_views=int(exception))])


def test_single_storey_fallback_keeps_an_explicit_structural_exception():
    f=make_floor(name=WHOLE)
    assert stratum(f)==WHOLE
    assert stratum(dict(f,annotated_floors_in_house=2)) is None
    assert stratum(dict(f,affected_rooms=2)) is None
    assert stratum(dict(f,unknown_rooms=1)) is None
    assert stratum(dict(f,rooms=1)) is None
    r=f['details'][0]
    for value in (dict(r,parts=5),dict(r,complex_reasons=['nonflat_ceiling']),dict(r,complex_reasons=['interior_obstruction'])):
        assert stratum(dict(f,details=[value])) is None
    assert stratum(dict(make_floor(),metric_valid=False))==STRICT
    assert stratum(make_floor(name=REGULAR))==REGULAR


def test_low_corner_whole_home_limits_shape_independently_of_view_occlusion():
    floor=make_floor(name=WHOLE)
    room=dict(floor['details'][0],max_corners=10)
    floor=dict(floor,affected_rooms=2,details=[room])
    assert low_corner_floor(floor) and stratum(floor) is None
    assert not low_corner_floor(dict(floor,structural_complex_rooms=2))
    assert not low_corner_floor(dict(floor,annotated_floors_in_house=2))
    assert not low_corner_floor(dict(floor,unknown_rooms=1))
    for change in (dict(max_corners=12),dict(parts=5),dict(complex_reasons=['interior_obstruction'])):
        assert not low_corner_floor(dict(floor,details=[dict(room,**change)]))
    assert all(VERTICAL_SPACE.search(s) for s in ('stair landing','Stairwell','loft','split-level'))
    assert not VERTICAL_SPACE.search('bedroom')


def test_house_is_unique_and_previous_houses_never_enter_a_new_role():
    houses=[]
    for j in range(15):
        h=str(j).zfill(4)
        f=make_floor(h,(STRICT,REGULAR,WHOLE)[j%3])
        if j==0: f['metric_valid']=False
        houses.append(dict(house=h,floors=[f]))
    houses[0]['floors'].append(dict(make_floor('0000',REGULAR),floor_id='floor_02'))
    groups=choose_houses(houses,{'0001'})
    first=allocate(groups,{})
    reordered=allocate(choose_houses(list(reversed(houses)),{'0001'}),{})
    assert first==reordered
    ids=[f['house_id'] for role in ROLES for _,f in first[role]]
    assert len(set(ids))==len(ids)==14 and '0001' not in ids
    assert [(s,f['floor_id']) for s,f in first['development'] if f['house_id']=='0000']==[(STRICT,'floor_01')]
    for rows in first.values(): assert {s for s,_ in rows}=={STRICT,REGULAR,WHOLE}


def test_mixed_source_splits_write_one_complete_frontend_report(tmp_path,monkeypatch):
    src=tmp_path/'dataset'
    write_jsonl(src/'samples/all_panoramas.jsonl',[dict(floor_uid=u,official_split=s) for u,s in
                [('a','train'),('b','val'),('outside','test')]])
    write_json_atomic(tmp_path/'cohort.json',dict(raw_root='rgb',development_reference=None,
        floors=[dict(dataset=str(src),role='development',floor_uid=u) for u in 'ab']))
    calls=[]
    monkeypatch.setattr('tools.cache_floor_feasibility.predict',lambda args:calls.append(args))
    cache_role(tmp_path,'development','cpu',True)
    assert len(calls)==1
    args=calls[0]
    assert args[args.index('--official-split')+1]=='all' and args[args.index('--floor-uids')+1:]==['a','b','--dry-run']
    assert review_source(tmp_path,'development')==tmp_path/'review/development'
