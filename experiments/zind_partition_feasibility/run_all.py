import argparse
import json
import os
import platform
import random
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/portallayout_phase0_mpl')
from common import CFG, HERE, OUT, ROOT, digest, fingerprint, read, save
from parse_zind import image_signature, room_record


def parse_job(job):
    h,split,version,resume=job
    path=OUT/'cache'/'rooms'/(h+'.json.gz')
    try:
        raw=(ROOT/h/'zind_data.json').read_bytes()
        ann=json.loads(raw)
        key=digest(raw)+version+image_signature(h,ann)+split
        if resume and path.exists() and read(path).get('key')==key:
            return h,'cached'
        floors=ann['merger']
        scale=ann.get('scale_meters_per_coordinate') or {}
        rows=[room_record(h,f,r,parts,scale.get(f),split) for f,rooms in floors.items() for r,parts in rooms.items()]
        save(path,dict(key=key,house=h,split=split,floors={f:scale.get(f) for f in floors},rows=rows))
        return h,'ok'
    except Exception:
        msg=traceback.format_exc()
        save(path,dict(house=h,split=split,rows=[],floors={},error=msg))
        return h,msg


def pool(fn,jobs,workers):
    with ProcessPoolExecutor(workers) as executor:
        for n,(h,state) in enumerate(executor.map(fn,jobs),1):
            if n%100==0 or state not in ('cached','ok'):
                print(n,h,state,flush=True)


def preflight(splits,version):
    import matplotlib.pyplot as plt
    import numpy as np
    from geometry import components
    from parse_zind import matrix, transformed
    from shapely.geometry import Polygon
    from geometry import corners
    from sampling import visibility, plans
    test_poly=Polygon([(0,0),(3,0),(3,1),(1,1),(1,3),(0,3)])
    v=visibility(test_poly,[2.5,0.5],[])
    assert 0<v.area<test_poly.area and len(corners(test_poly))==6
    from geometry import iou
    box=Polygon([(0,0),(1,0),(1,1),(0,1)])
    assert iou(box,visibility(box,[.5,.5],[]))>0.999999
    t=matrix({'floor_plan_transformation':{'translation':[2,3],'rotation':90,'scale':2}},3)
    assert np.allclose(transformed([[1,0]],t),[[6,15]])
    assert components(['a','b'],[('a','b'),('a','b')],[0])==[['a','b']]
    cam=list(range(5)); labels=['a']*3+['b']*2
    sam=plans(np.c_[cam,cam],labels,4,CFG['seed'])
    assert len(sam['random'])==5 and len(sam['opening'])==3
    assert abs(sum(w for c,w in sam['random'].items() if sum(i<3 for i in c)==2)-.6)<1e-12
    assert all(len(c)==4 for method in sam.values() for c in method)
    houses=random.Random(CFG['seed']).sample(sorted(splits['train']),3)+['0528','0880','0128']
    dest=OUT/'preflight'
    dest.mkdir(parents=True,exist_ok=True)
    checked=[]
    for h in houses:
        split=next(k for k,v in splits.items() if h in v)
        _,status=parse_job((h,split,version,True))
        assert status in ('ok','cached'),status
        rows=read(OUT/'cache/rooms'/(h+'.json.gz'))['rows']
        row=max(rows,key=lambda r:len(r['partial_room_ids']) if r['room_polygon'] else -1)
        if h in ('0528','0880'):
            floor,room=('floor_01','complete_room_07') if h=='0528' else ('floor_02','complete_room_03')
            row=next(r for r in rows if r['floor_id']==floor and r['complete_room_id']==room)
            assert sorted(row['region_pano_counts'].values())==([4,5] if h=='0528' else [2,3])
            assert row['eligibility_flags']['S3'],row['graph']
        if h=='0128':
            assert all(r['scale_meters_per_coordinate'] is None for r in rows)
        fig,ax=plt.subplots()
        for reg,xy in row['region_polygons'].items():
            if xy:
                ax.fill(*np.array(xy).T,alpha=.25,label=reg)
        if row['room_polygon']:
            ax.plot(*np.array(row['room_polygon']).T,'k-')
        for p in row['panos'].values():
            if p['center']:
                ax.plot(*p['center'],'.b' if p['primary'] else '.k')
        for s in row['graph']['side_openings']:
            ax.plot(*np.array(s['xy']).T,'r-')
        ax.set(aspect='equal',title=row['uid'])
        fig.savefig(dest/(h+'.png')); plt.close(fig)
        checked.append(dict(house=h,room=row['uid'],valid=row['region_pano_counts'],
                            union_iou=row['graph']['union_iou'],whole_repeat=row['whole_min_repeat_iou']))
    save(dest/'checks.json',dict(rooms=checked,synthetic_random_2plus2=0.6))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--workers',type=int,default=CFG['workers'])
    parser.add_argument('--stage',choices=['all','preflight','abcd','ef','report'],default='all')
    a=parser.parse_args()
    splits=read(ROOT/'zind_partition.json')
    official=[h for hs in splits.values() for h in hs]
    assert len(set(official))==len(official)
    extra=sorted(p.name for p in ROOT.iterdir() if p.name.isdigit() and p.name not in set(official))
    if extra:
        splits['unassigned']=extra
    jobs=[(h,s) for s,hs in splits.items() for h in hs]
    version=fingerprint(['parse_zind.py','geometry.py','config.yaml','common.py'])
    import numpy, shapely, scipy, PIL, matplotlib
    save(OUT/'logs'/('command_'+a.stage+'.json'),dict(command=[sys.executable,*sys.argv],
        python=sys.version,platform=platform.platform(),seed=CFG['seed'],workers=a.workers,
        libs={m.__name__:m.__version__ for m in (numpy,shapely,scipy,PIL,matplotlib)},
        git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),
        partition_sha256=digest((ROOT/'zind_partition.json').read_bytes()),parse_version=version,
        source_hashes={p.name:digest(p.read_bytes()) for p in HERE.glob('*.py')}))
    if a.stage in ('preflight','abcd','all'):
        preflight(splits,version)
        from audit import coordinate_replay,legacy_regression
        save(OUT/'preflight/official_transform.json',coordinate_replay())
        if a.stage=='all':
            legacy_regression()
    if a.stage in ('abcd','all'):
        pool(parse_job,[(h,s,version,a.resume) for h,s in jobs],a.workers)
        from report import first_report
        first_report(jobs)
    if a.stage in ('ef','all'):
        from sampling import sample_job
        sv=fingerprint(['sampling.py','geometry.py','config.yaml','common.py'])
        pool(sample_job,[(h,sv,a.resume) for h,s in jobs],a.workers)
    if a.stage in ('report','all'):
        from report import first_report,final_report
        if a.stage=='report':
            first_report(jobs)
        final_report(jobs)


if __name__=='__main__':
    main()

