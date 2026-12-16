import numpy as np
import pytest
from shapely.geometry import box
from portallayout.continuity_evidence import pool, probe, assessment, summary, records
from portallayout.continuity_evidence.discrimination import metrics
from portallayout.continuation.inputs import public
from experiments.polylayout_continuation.test_geometry import _room


def test_grouping_covers_every_pair_once():
    assert len(set(sum(pool.SPLITS,()))) == 6
    assert all(sorted(''.join(x)) == list('0123') for x in pool.SPLITS)
    bad={'status':'failed'}
    ok=dict(status='ok', polygon=[[0,0],[1,0],[1,1],[0,1]])
    preds={k:ok for k in ['whole',*sum(pool.SPLITS,())]}
    preds['12']=bad
    assert [r['status'] for r in pool.partition_pool(preds)]==['ok','ok','ok','failed']


def test_first_intersection_uses_exterior_of_union():
    obs=dict(centers=np.array([[.2,.5],[1.8,.5]]),rays=np.array([[[1.,0]], [[-1.,0]]]))
    row=dict(status='ok',polygons=[list(p.exterior.coords) for p in (box(0,0,1.1,1),box(.9,0,2,1))])
    geom,d=pool.footprint(obs,row)
    assert geom.area==pytest.approx(2.)
    np.testing.assert_allclose(d,1.8)


def test_prediction_uses_identical_five_without_annotation(monkeypatch):
    s=_room()
    calls=[]
    def solve(obs,arm,depth):
        assert not set(('gt','valid','polygon','continuation'))&set(obs)
        calls.append(depth.copy())
        return dict(status='ok',polygons=[],seconds=0)
    monkeypatch.setattr(pool.geometry,'solve',solve)
    d=s['near'].copy()
    pool.generate(public(s),d)
    assert len(calls)==5
    for (step,offset),v in zip(pool.SAMPLING,calls):
        np.testing.assert_array_equal(v,d[:,offset::step])


def test_only_semantic_channel_shifts():
    X=np.random.RandomState(2).randn(3,256,10)
    w={'combined':[0,1,1,1,1,1,1]}
    Y=X.copy()
    Y[:,:,8]=np.roll(Y[:,:,8],64,axis=1)
    expected=probe.predict(Y,w)
    assert not np.allclose(expected,probe.predict(X,w))
    np.testing.assert_allclose(expected,probe.predict(X,w,offset=64))


def test_strict_label_no_annotation_is_unknown():
    s=dict(gt=np.ones((1,256)))
    assert np.all(records.labels(s,dict(raw_wdo_counts={}))['y']==-1)


def test_label_distance_and_bad_candidates_independent():
    s=dict(gt=np.array([[1.4,1.6,1.]]),centers=[[0.,0.]],
           rays=np.array([[[1.,0.],[1.,0.],[-1.,0.]]]),view_ids=['a'],
           valid=np.ones((1,3),bool))
    r=dict(raw_wdo_counts={'openings':1},panos={'a':{'region':'x'}},
           region_polygons={'x':list(box(-1,-1,1,1).exterior.coords)},
           graph=dict(side_openings=[dict(region='x',status='matched',xy=[[1,-.4],[1,.4]])]))
    assert records.labels(s,r)['y'].tolist()==[[-1,1,0]]


def test_transitions_count_new_errors_separately_from_repairs():
    gt=np.full(5,4.)
    result=assessment.transition(np.array([1,1,0,0,-1]),gt,np.ones(5,bool),np.array([2,4,7,4,4]),
                                 np.array([4,1,4,5,5]),np.ones(5),np.full(5,8))
    for key in ('restore','harm','remove','create'):
        assert result[key+'_counts']==[1,1]
    assert result['legacy_far'] is None and result['retention']==.5


def test_gate_failure_and_deterministic_ties():
    def candidate(base,r):
        return dict(terms=dict(base=base,geo=0,reliability=r,continuity=[0.]*4))
    a,b=candidate(0,1),candidate(0,0)
    assert pool.choices([a,b],0,0)['aligned']==0
    assert pool.choices([a,b],.05,.1)['aligned']==1
    assert pool.choices([{},{}],.1,.1)['geo'] is None
    data=dict(terms=[a,b],values=[dict(iou=1.,false=0.,legacy_far=1.,retention=q) for q in (1.,.9)])
    grid=assessment.calibrate({'u':{str(s):data for s in records.SEEDS}})
    assert grid['selected'] is None


def test_paired_missing_and_house_counts():
    a={'a/1':1.,'a/2':0.,'b/1':2.,'b/2':None}
    b={k:0. for k in a}
    x=summary.paired(a,b,lower=True)
    assert (x['houses'],x['n'],x['improved'],x['tied'])==(2,3,2,1)
    assert x['leave_one_out']==[-2.,-.5]
    assert summary.complete([.5,None,.5]) is None


def test_precision_on_positive_only_is_not_ap():
    m=metrics(np.ones(3),np.array([.4,.8,1.]))
    assert m['ap'] is None and m['recall']==pytest.approx(2/3)
