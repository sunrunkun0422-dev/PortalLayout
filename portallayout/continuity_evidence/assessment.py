"""Metrics are derived from final footprints only. Oracle indices are never model inputs."""
from functools import lru_cache
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from portallayout.continuity_evidence import pool
from portallayout.continuity_evidence.records import (
    ROOT,read,save,read_npz,room,sample,label_path,digest,SEEDS)
from portallayout.continuation.verify import targets


def transition(y,gt,valid,initial,final,near,far):
    inside=valid&np.isfinite(initial)&np.isfinite(final)
    a,b=initial-gt,final-gt
    go,stop=(y==1)&inside,(y==0)&inside
    # Even unlabelled rooms permit aggregate geometry-only evaluation.
    n,f,_=targets(near,far,gt,inside)
    ok=abs(a)<=.25
    fixed=abs(b)<=.25
    items={
        'restore':(go&(a<-.5),fixed),'harm':(go&ok,b<-.5),
        'remove':(stop&(a>.5),fixed),'create':(stop&ok,b>.5),
        'retention':(go,fixed),'truncation':(go,b<-.5),'false':(stop,b>.5),
        'legacy_far':(f,fixed),'legacy_false':(n,b>.5),'extreme':(inside,b>2),
        'over':(inside,b>.5),'short':(inside,b<-.5)}
    stats={}
    for key,(mask,event) in items.items():
        count,total=int((mask&event).sum()),int(mask.sum())
        stats[key]=count/total if total else None
        stats[key+'_counts']=[count,total]
    return stats


def known_group(raw,ids):
    regions=[raw['panos'][p]['region'] for p in ids]
    groups=set()
    for cut in raw['graph']['cuts']:
        if not cut['valid'] or len(cut['edge_ids'])!=1:
            continue
        sides=sorted(''.join(str(i) for i,r in enumerate(regions) if r in s)
                     for s in cut['sides'])
        if tuple(sides) in pool.SPLITS:
            groups.add(pool.SPLITS.index(tuple(sides))+1)
    return next(iter(groups)) if len(groups)==1 else None


@lru_cache(None)
def ledger(stage):
    return read(ROOT/'pools'/stage/'index.json')


def measure(job):
    stage,u=job
    split=stage=='pairs'
    src='four' if split else stage
    s=sample(u,src)
    y=read_npz(label_path(u,src))['y']
    truth=Polygon(s['polygon'])
    group=known_group(room(u),s['view_ids']) if split else None
    centers=s['centers']
    result={}
    for seed in SEEDS:
        p=ROOT/'pools'/stage/str(seed)/(u+'.json')
        assert ledger(stage)[u][str(seed)]==digest(p)
        blob=read(p)
        assert blob['ids']==s['view_ids'].tolist()
        rows=blob['pool']
        hits=read_npz(p.with_suffix('.npz'))['hits']
        assert pool.fingerprint(rows,hits)==blob['sha']
        values=[]
        for i,r in enumerate(rows):
            scores=dict(iou=None,external=None,missed=None)
            if r['status']=='ok':
                footprint=unary_union([Polygon(x) for x in r['polygons']])
                scores.update(iou=truth.intersection(footprint).area/truth.union(footprint).area,
                              external=footprint.difference(truth.buffer(.25)).area/truth.area,
                              missed=truth.difference(footprint).area/truth.area)
            scores.update(transition(y,s['gt'],s['valid'],hits[0],hits[i],s['near'],s['far']))
            values.append(scores)
        record=dict(sha=blob['sha'],values=values,terms=[dict(terms=r.get('terms')) for r in rows])
        if split:
            record['truth']=group
            record['distance']=int(np.argmin([sum(np.linalg.norm(centers[int(a)]-centers[int(b)])
                                                 for a,b in keys) for keys in pool.SPLITS]))+1
        result[str(seed)]=record
    return u,result


def oracle(values,start=0):
    candidates=[(r['iou'],-i) for i,r in enumerate(values) if i>=start and r['iou'] is not None]
    return -max(candidates)[1] if candidates else None


def decide(row,wr,wo):
    split='truth' in row
    choices=pool.choices(row['terms'],wr,wo,split)
    choices['original']=0
    choices['upper']=oracle(row['values'])
    if split:
        choices.update(distance=row['distance'],truth=row['truth'],best_split=oracle(row['values'],1))
    return choices


def mean(values):
    x=[v for v in values if v is not None]
    return float(np.mean(x)) if x else None


def calibrate(records):
    grid=[]
    for wr in (.025,.05,.1):
        for wo in (.025,.05,.1):
            compared=[]
            for runs in records.values():
                for r in runs.values():
                    choices=decide(r,wr,wo)
                    i,j=choices['geo'],choices['aligned']
                    if None not in (i,j):
                        compared.append((r['values'][i],r['values'][j]))
            changes={}
            for k in ('retention','iou','false','legacy_far'):
                changes[k]=mean([b[k]-a[k] for a,b in compared if None not in (a[k],b[k])])
            ok=(len(compared)==len(records)*len(SEEDS) and
                all(changes[k] is not None and changes[k]>=-.01 for k in ['retention','legacy_far']))
            grid.append(dict(wr=wr,wo=wo,delta=changes,coverage=len(compared),protected=ok))
    feasible=[v for v in grid if v['protected']]
    selected=max(feasible,key=lambda r:r['delta']['iou']) if feasible else None
    return dict(grid=grid,selected=selected,feasible=bool(feasible))
