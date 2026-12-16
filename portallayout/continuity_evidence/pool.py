"""Build a common set before computing GT-free scores or opening the evaluator."""
import hashlib
import time
import numpy as np
from shapely.geometry import Polygon,Point
from shapely.ops import unary_union
from experiments.polylayout_continuation import geometry
from portallayout.continuation.reprojection import first_hits
from portallayout.continuation.verify import verify
from portallayout.continuity_evidence.probe import features,predict

SAMPLING=((1,0),(2,0),(2,1),(4,0),(4,2))
SPLITS=(("01","23"),("02","13"),("03","12"))
SHIFTS=(0,64,128,192)


def generate(obs,depth):
    pool=[]
    for stride,offset in SAMPLING:
        cols=slice(offset,None,stride)
        thin={k:v if k in ('centers','ceiling') else v[:,cols] for k,v in obs.items()}
        fit=geometry.solve(thin,'T2',depth[:,cols])
        pool.append(dict(status=fit['status'],reason=fit.get('reason'),polygons=fit['polygons'],
                         seconds=fit['seconds'],stride=stride,offset=offset))
    return pool


def partition_pool(predictions):
    pool=[]
    for keys in [('whole',),*SPLITS]:
        parts=[predictions[k] for k in keys]
        failed=[v for v in parts if v['status']!='ok']
        pool.append(dict(status=failed[0]['status'] if failed else 'ok',keys=list(keys),
                         polygons=[] if failed else [p['polygon'] for p in parts],
                         seconds=sum(v.get('seconds',0.) for v in parts)))
    return pool


def footprint(obs,row):
    if row['status']!='ok':
        return None,None
    poly=unary_union([Polygon(r) for r in row['polygons']])
    if poly.is_empty or not poly.is_valid:
        return None,None
    # A polygon missing a camera remains an attempted fit for IoU reporting.
    rings=[r for p in getattr(poly,'geoms',[poly]) for r in (p.exterior,*p.interiors)]
    hits=np.minimum.reduce([first_hits(obs,list(r.coords)[:-1]) for r in rings])
    return poly,hits


def terms(obs,x,coeff,pool):
    near,far=obs['near'],obs['far']
    depth=x['depth']
    _,mask,_=verify(obs,depth,1)
    active=far-near>=.5
    F=features(obs,x)
    probs=[predict(F,coeff,offset=shift) for shift in SHIFTS]
    pn,pf=x['combined'][...,0],x['combined'][...,1]
    def mean(a,subset):
        return float(a[subset].mean()) if subset.any() else 0.
    def clip(a):
        return np.clip(a,0,1)
    hits=[]
    for row in pool:
        polygon,h=footprint(obs,row)
        if h is None:
            hits.append(np.full_like(depth,np.nan,dtype=float))
            continue
        inside=np.array([polygon.covers(Point(c)) for c in obs['centers']])
        h[~inside]=np.nan
        hits.append(h)
        row['outside']=int((~inside).sum())
        if not np.isfinite(h).all():
            row['unscorable']='missing camera or ray'
            continue
        vertices=sum(len(p.exterior.coords)-1+sum(len(i.coords)-1 for i in p.interiors)
                     for p in getattr(polygon,'geoms',[polygon]))
        raw=clip(abs(h-depth))+.25*clip(depth-h-.1)
        row['terms']=dict(base=float(raw.mean()+.0005*vertices),
            geo=.025*mean(clip(abs(h-near)),mask),
            reliability=mean(pn*clip(abs(h-near))+pf*clip(abs(h-far)),active),
            continuity=[mean(prob*pf*clip(far-h-.25),active) for prob in probs])
    return np.stack(hits)


def scores(row,wr,wo):
    t=row.get('terms')
    if not t:
        return None
    search=t['base']
    geo=search+t['geo']
    reliable=geo+wr*t['reliability']
    return dict(search=search,geo=geo,reliable=reliable,**{
        k:reliable+wo*v for k,v in zip(['aligned','shift64','shift128','shift192'],t['continuity'])})


def choices(pool,wr,wo,split=False):
    table=[scores(row,wr,wo) for row in pool]
    result={}
    for key in ('search','geo','reliable','aligned','shift64','shift128','shift192'):
        valid=[(v[key],i) for i,v in enumerate(table) if v is not None]
        result[key]=min(valid)[1] if valid else None
        if split and key in ('geo','aligned'):
            pairs=[v for v in valid if v[1]>0]
            result[key+'_split']=min(pairs)[1] if pairs else None
    return result


def fingerprint(pool,hits):
    h=hashlib.sha256()
    for row in pool:
        h.update(row['status'].encode())
        for ring in row['polygons']:
            h.update(np.asarray(ring,dtype='<f8').tobytes())
    h.update(hits.astype('<f8').tobytes())
    return h.hexdigest()
