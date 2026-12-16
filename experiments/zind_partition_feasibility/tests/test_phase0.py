import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geometry import components, manhattan, matching, opening_graph, shape_stats
from parse_zind import matrix, transformed
from sampling import Coverage, plans, visibility


def test_pose_and_missing_metric():
    p={'floor_plan_transformation':{'rotation':90,'translation':[1,2],'scale':2}}
    assert np.allclose(transformed([[1,0]],matrix(p,None)),[[1,4]])
    assert np.allclose(transformed([[1,0]],matrix(p,3)),[[3,12]])
    assert matrix({},None) is None
    assert shape_stats(box(0,0,2,4),False)['room_area'] is None


def test_balanced_three_plus_two():
    xy=np.array([[0,0],[1,0],[2,0],[3,0],[4,0]])
    s=plans(xy,['a','a','a','b','b'],4,20261209)
    balanced={c for c in itertools.combinations(range(5),4) if sum(i<3 for i in c)==2}
    assert len(balanced)==3 and len(s['random'])==5
    assert set(s['opening'])==balanced and sum(s['random'][c] for c in balanced)==pytest.approx(.6)
    for method in s.values():
        assert sum(method.values())==pytest.approx(1)
        assert all(len(set(c))==4 for c in method)
    all_four=plans(xy[:4],['a','a','b','b'],4,1)
    assert all(list(method)==[(0,1,2,3)] for method in all_four.values())


def test_unequal_capacity_and_more_regions_than_budget():
    xy=np.c_[np.arange(7),np.zeros(7)]
    labels=['a']*4+['b','c','d']
    for k in [2,3,4,6]:
        s=plans(xy,labels,k,42)
        for choice in s['opening']:
            assert len(set(labels[i] for i in choice))==min(k,4)


def test_shared_opening_dedup_and_ambiguity():
    aa,bb=box(0,0,1,1),box(1,0,2,1)
    seg=[[1,.2],[1,.8]]
    def ob(k,p,rev=False):
        return dict(region=k,pano=p,xy=seg[::-1] if rev else seg)
    obs=[ob('a','1'),ob('a','2'),ob('b','3',True)]
    graph=opening_graph({'a':aa,'b':bb},obs,box(0,0,2,1),True)
    assert matching(seg,seg[::-1])
    assert len(graph['side_openings'])==2 and len(graph['pairs'])==1 and graph['cuts'][0]['valid']
    graph=opening_graph({'a':aa,'b':bb},obs+[ob('b','3')],box(0,0,2,1),True)
    assert not graph['pairs']
    assert components('abc',[('a','b'),('b','c'),('a','c')],[0])==[['a','b','c']]
    assert components('ab',[('a','b'),('a','b')],[0,1])==[['a'],['b']]


def test_area_wall_corner_and_internal():
    g=box(0,0,2,1);left,right=box(0,0,1,1),box(1,0,2,1)
    c=Coverage(g,[left,right],[left,right],True)
    assert np.allclose(c((0,1)),[1,1,1,1])
    # Three of six exterior length units and two original corners on each side.
    assert np.allclose(c((0,)),[.5,.5,.5,0],atol=3e-6)
    obstacle=box(.9,.25,1.1,.75)
    assert visibility(g,[.25,.5],[]).area==pytest.approx(g.area)
    assert visibility(g,[.25,.5],[obstacle]).area<g.area
    assert visibility(g,[-1,0],[]) is None


def test_manhattan_shared_axis():
    from shapely.affinity import rotate
    rect=box(0,0,2,1)
    assert manhattan(rect,{'a':rect,'b':rotate(rect,90)})[1]['5/0.95']['kind']=='M1'
    assert manhattan(rect,{'a':rect,'b':rotate(rect,25)})[1]['5/0.95']['kind']=='M2'
    assert manhattan(rect,{'a':rect,'b':None})[1]['5/0.95']['kind']=='M5'

