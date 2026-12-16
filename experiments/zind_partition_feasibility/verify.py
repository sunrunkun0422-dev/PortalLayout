import json
from itertools import combinations

import numpy as np
import pandas as pd
from shapely.ops import unary_union

from common import CFG, OUT, ROOT, read, save
from geometry import polygon
from sampling import sample_room


def verify(jobs):
    df=pd.read_csv(OUT/'statistics/rooms.csv')
    assert df.uid.is_unique
    exp=pd.read_csv(OUT/'statistics/sampling_rooms.csv')
    scores=[k for k in exp.columns if k.split('_')[0] in ('random','fps','opening','oracle') and k!='oracle_searched']
    assert np.isfinite(exp[scores].values).all()
    assert np.min(exp[scores].values)>=-1e-7 and np.max(exp[scores].values)<=1+1e-7
    fixed=exp[exp.n==exp.k]
    for met in ('area','wall','corner','worst'):
        cols=[k+'_'+met for k in ('random','fps','opening','oracle')]
        assert (fixed[cols].max(axis=1)-fixed[cols].min(axis=1)).max()<=1e-8
    assert (exp.oracle_area-exp[['random_area','fps_area','opening_area']].max(axis=1)).min()>=-1e-8
    singles=pd.read_csv(OUT/'statistics/single_visibility.csv')
    assert singles[['area','wall','corner','unseen_area']].min().min()>=-1e-7
    assert singles[['area','wall','corner','unseen_area']].max().max()<=1+1e-7
    assert np.allclose(singles.area+singles.unseen_area,1)
    idx=[json.loads(l) for l in (OUT/'manifests/room_index.jsonl').open()]
    assert len(idx)==len(df) and set(i['uid'] for i in idx)==set(df.uid)
    budgets=0
    with (OUT/'manifests/all_rooms.jsonl').open('rb') as f:
        for item in idx:
            assert f.tell()==item['offset']
            r=json.loads(f.read(item['length']))
            assert item['uid']==r['uid']
            for row in r['sampling']['experiments']:
                ids=set(row['pool'])
                assert len(ids)==row['n']
                for picked in row['example'].values():
                    assert len(set(picked))==row['k'] and ids.issuperset(picked)
                    budgets+=1
            flags=r['eligibility_flags']
            assert not flags['S7'] or flags['S3']
            assert not flags['S5'] or flags['S4']
            assert not flags['S4'] or flags['S3']
            assert not flags['S3'] or flags['S2']
            assert not flags['S2'] or flags['S1']
    regressions=[]
    for h,f,rid in [('0528','floor_01','complete_room_07'),('0880','floor_02','complete_room_03')]:
        data=read(OUT/'cache/rooms'/(h+'.json.gz'))
        room=next(r for r in data['rows'] if r['floor_id']==f and r['complete_room_id']==rid)
        from parse_zind import room_record
        ann=read(ROOT/h/'zind_data.json')
        replay=room_record(h,f,rid,ann['merger'][f][rid],ann['scale_meters_per_coordinate'][f],room['split'])
        assert json.loads(json.dumps(replay,allow_nan=False))==room
        g=polygon(room['room_polygon'])
        result=read(OUT/'cache/visibility'/(h+'.json.gz'))['rows'][room['uid']]
        assert sample_room(room)==result
        row=next(x for x in result['experiments'] if x['source']=='official' and x['k']==4)
        values=[];balanced=[]
        for ids in combinations(row['pool'],4):
            geom=unary_union([polygon(room['panos'][pid]['visible']).intersection(g) for pid in ids])
            value=geom.area/g.area
            values.append(value)
            if sum(room['panos'][pid]['region']==room['partial_room_ids'][0] for pid in ids)==2:
                balanced.append(value)
        assert abs(row['scores']['opening'][0]-np.mean(balanced))<1e-6
        assert abs(row['scores']['random'][0]-np.mean(values))<1e-6
        regressions.append(dict(room=room['uid'],total=len(values),balanced=len(balanced),
            random_area=float(np.mean(values)),opening_area=float(np.mean(balanced))))
    issues=[h for h,s in jobs if read(OUT/'cache/rooms'/(h+'.json.gz')).get('error')]
    fig_count=len(list((OUT/'figures').glob('*.png')))
    cases=pd.read_csv(OUT/'cases/index.csv')
    assert cases.uid.is_unique and len(cases)>=min(CFG['case_count'],read(OUT/'cases/selection.json')['eligible_rooms'])
    for folder,count in [('figures',9),('cases',len(cases))]:
        for ext in ('pdf','png'):
            assert len(list((OUT/folder).glob('*.'+ext)))>=count
    save(OUT/'logs/validation.json',dict(status='passed',houses=len(jobs),parse_failures=issues,
        room_count=len(df),single_visibility_rows=len(singles),method_selections_checked=budgets,
        fixed_pool_experiments=len(fixed),exact_geometry_replay=regressions,
        cases=len(cases),figures=fig_count))

