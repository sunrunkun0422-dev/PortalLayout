import math
from collections import Counter
from itertools import combinations, product

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union, polygonize, transform
from shapely.prepared import prep

from common import CFG, OUT, digest, read, save
from geometry import corners, diagonal, polygon


def visibility(g,center,obstacles):
    """Closest positive intersection along rays immediately around every vertex."""
    if not g.contains(Point(center)):
        return None
    rings=[np.asarray(g.exterior.coords)]+[np.asarray(p.exterior.coords) for p in obstacles if p]
    if any(p.contains(Point(center)) for p in obstacles if p):
        return None
    starts=np.vstack([r[:-1] for r in rings])-center
    edges=np.vstack([np.diff(r,axis=0) for r in rings])
    angles=np.arctan2(starts[:,1],starts[:,0])
    angles=np.unique((angles[:,None]+np.array([-1e-8,0.,1e-8])).ravel()%(2*np.pi))
    dirs=np.c_[np.cos(angles),np.sin(angles)][:,None,:]
    denom=np.cross(dirs,edges)
    with np.errstate(divide='ignore',invalid='ignore'):
        dist=np.cross(starts,edges)/denom
        t=np.cross(starts,dirs)/denom
    hit=np.where((abs(denom)>1e-14)&(dist>=0)&(t>=-1e-12)&(t<=1+1e-12),dist,np.inf).min(axis=1)
    if not np.isfinite(hit).all():
        return None
    poly=Polygon(center+dirs[:,0,:]*hit[:,None])
    if not poly.is_valid:
        poly=poly.buffer(0)
    return poly.intersection(g) if not poly.is_empty else None


def distributions(labels,k):
    groups=[tuple(i for i,v in enumerate(labels) if v==r) for r in sorted(set(labels))]
    quota=[0]*len(groups)
    while True:
        active=[i for i,s in enumerate(groups) if quota[i]<len(s)]
        rem=k-sum(quota)
        if not rem or rem<len(active):
            break
        for i in active:
            quota[i]+=1
    options=[]
    for extra in combinations(active,rem):
        options.append([v+(i in extra) for i,v in enumerate(quota)])
    return groups,options


def plans(xy,labels,k,seed):
    rng=np.random.default_rng(seed)
    n=len(labels)
    groups,options=distributions(labels,k)
    exact=math.comb(n,k)<=CFG['max_exact']
    if exact:
        random={c:1/math.comb(n,k) for c in combinations(range(n),k)}
        opening=Counter()
        for allocation in options:
            weight=1/len(options)/math.prod(math.comb(len(s),a) for s,a in zip(groups,allocation))
            for choice in product(*(combinations(s,a) for s,a in zip(groups,allocation))):
                opening[tuple(sorted(sum(choice,())))]+=weight
    else:
        random,opening=Counter(),Counter()
        for i in range(CFG['mc']):
            random[tuple(sorted(rng.choice(n,k,replace=False)))]+=1/CFG['mc']
            allocation=options[rng.integers(len(options))]
            choice=[idx for group,a in zip(groups,allocation) for idx in rng.choice(group,a,replace=False)]
            opening[tuple(sorted(choice))]+=1/CFG['mc']
    fps=Counter()
    for start in range(n):
        selected=[start]
        nearest=np.full(n,np.inf)
        while len(selected)<k:
            nearest=np.minimum(nearest,np.sum((xy-xy[selected[-1]])**2,axis=1))
            nearest[selected]=-1
            selected.append(int(np.argmax(nearest)))
        fps[tuple(sorted(selected))]+=1/n
    return dict(random=random,fps=fps,opening=opening)


def valid_views(r,g,obstacles):
    by_source={}
    for source in ('official','ray')+ (('ray_internal',) if obstacles else ()):
        views={}
        for pid in sorted(r['valid_pano_ids']):
            p=r['panos'][pid]
            if source=='official':
                v=polygon(p.get('visible'))
            else:
                v=visibility(g,p['center'],obstacles if source=='ray_internal' else [])
            if v is not None:
                v=v.intersection(g)
                if not v.is_empty and v.area>0:
                    views[pid]=v
        by_source[source]=views
    return by_source


def intervals(lines,edge):
    if lines.is_empty:
        return []
    if lines.geom_type=='LineString':
        a,b=lines.coords[0],lines.coords[-1]
        return [sorted([edge.project(Point(a)),edge.project(Point(b))])]
    return [s for part in getattr(lines,'geoms',[]) for s in intervals(part,edge)]


def boundary_atoms(g,vs):
    eps=diagonal(g)*CFG['epsilon_diagonal']
    padded=[v.buffer(eps,resolution=1) for v in vs]
    vertex=corners(g)
    corner_masks=[sum(1<<i for i,v in enumerate(padded) if v.covers(Point(pt))) for pt in vertex]
    lengths=Counter()
    xy=list(g.exterior.coords)
    for pair in zip(xy,xy[1:]):
        edge=LineString(pair)
        if edge.length==0:
            continue
        runs=[intervals(v.intersection(edge),edge) for v in padded]
        breaks=sorted(set([0.,edge.length]+[s for group in runs for interval in group for s in interval]))
        for a,b in zip(breaks,breaks[1:]):
            mid=(a+b)/2
            mask=sum(1<<i for i,group in enumerate(runs) if any(u<=mid<=v for u,v in group))
            lengths[mask]+=(b-a)/g.length
    return lengths,{m:n/len(vertex) for m,n in Counter(corner_masks).items()}


def area_atoms(g,regions,views):
    """Disjoint faces formed by all visibility and local layout boundaries."""
    original_g,original_regions,original_views=g,regions,views
    # Node almost coincident edges on a common grid (one hundred-millionth
    # of the room diagonal); validate the resulting areas in original units.
    step=diagonal(g)*1e-8
    def snap(poly):
        return transform(lambda x,y:(np.rint(np.asarray(x)/step)*step,
                                     np.rint(np.asarray(y)/step)*step),poly).buffer(0)
    g=snap(g)
    regions=list(map(snap,regions))
    views=list(map(snap,views))
    pr=[prep(v) for v in views]
    rg=[prep(p) for p in regions]
    cover=prep(g)
    lines=[g.boundary]+[p.boundary for p in regions+views]
    cells=polygonize(unary_union(lines))
    weights=Counter()
    regional=[Counter() for p in regions]
    for cell in cells:
        if cell.area<=g.area*1e-14:
            continue
        pt=cell.representative_point()
        if not cover.covers(pt):
            continue
        mask=sum(1<<i for i,v in enumerate(pr) if v.covers(pt))
        weights[mask]+=cell.area/g.area
        for i,reg in enumerate(rg):
            if reg.covers(pt):
                regional[i][mask]+=cell.area/regions[i].area
    # A degenerate overlay occasionally loses tiny faces. Fall back to direct
    # polygon operations if the subdivision disagrees with a singleton area.
    stable=abs(sum(weights.values())-1)<1e-6 and all(
        abs(sum(x for m,x in weights.items() if m&(1<<i))-v.area/g.area)<1e-6
        for i,v in enumerate(original_views))
    stable=stable and all(abs(sum(s.values())-original_g.intersection(reg).area/reg.area)<1e-6
                          for s,reg in zip(regional,original_regions))
    return weights,regional,stable


class Coverage:
    def __init__(self,g,regions,views,compare):
        self.g,self.regions,self.views=g,regions,views
        self.wall,self.corner=boundary_atoms(g,views)
        self.stable=False
        if compare:
            self.area,self.local,self.stable=area_atoms(g,regions,views)
        self.cache={}

    def __call__(self,ids):
        mask=sum(1<<i for i in ids)
        if mask not in self.cache:
            def total(atoms):
                return min(1.,max(0.,sum(x for m,x in atoms.items() if m&mask)))
            if self.stable:
                area=total(self.area)
                worst=min((total(s) for s in self.local),default=None)
            else:
                v=unary_union([self.views[i] for i in ids])
                area=min(1.,v.area/self.g.area)
                worst=min((min(1.,v.intersection(p).area/p.area) for p in self.regions),default=None)
            self.cache[mask]=(area,total(self.wall),total(self.corner),worst)
        return self.cache[mask]


def weighted(w,metrics):
    return np.sum([weight*np.asarray(metrics(c),float) for c,weight in w.items()],axis=0).tolist()


def sample_room(r):
    g=polygon(r['room_polygon'])
    if g is None:
        return dict(status='missing_or_conflicting_complete',single=[],experiments=[],complement=[])
    local={k:polygon(v) for k,v in r['region_polygons'].items()}
    raw_regions=[p for p in local.values() if p is not None]
    graph=r['graph']
    allowed=[c for c in graph['cuts'] if c['valid'] and (len(local)>2 or len(c['edge_ids'])==1)]
    ok=bool(allowed and graph['connected'] and len(raw_regions)==len(local))
    obstacles=[p for p in (polygon(loop) for loop in r['internal']) if p is not None]
    views=valid_views(r,g,obstacles)
    result=dict(status='ok',single=[],experiments=[],complement=[],visibility_intersection=[])
    for pid in sorted(set(views['official'])&set(views['ray'])):
        a,b=views['official'][pid],views['ray'][pid]
        result['visibility_intersection'].append([pid,a.area/g.area,b.area/g.area])
    for source,all_views in views.items():
        ids=sorted(all_views)
        if not ids:
            continue
        pool=[i for i,pid in enumerate(ids) if r['panos'][pid]['image_status']=='readable']
        labels=[r['panos'][ids[i]]['region'] for i in pool]
        observed=set(labels)
        both_sides=any(all(observed.intersection(side) for side in c['sides']) for c in allowed)
        compare=ok and both_sides and len(pool)>=2
        metrics=Coverage(g,raw_regions,[all_views[pid] for pid in ids],compare)
        for i,pid in enumerate(ids):
            val=metrics((i,))
            result['single'].append([source,pid,*val[:3],1-val[0]])
        if not compare:
            continue
        xy=np.array([r['panos'][ids[i]]['center'] for i in pool])
        for k in CFG['budgets']:
            if len(pool)<k:
                continue
            seed=int(digest(('%s/%s/%s'%(CFG['seed'],r['uid'],k)).encode())[:16],16)
            methods=plans(xy,labels,k,seed)
            # Pool indices map identically for every method in this comparison.
            def score(choice):
                return metrics(tuple(pool[i] for i in choice))
            scores={method:weighted(w,score) for method,w in methods.items()}
            union=set().union(*(set(w) for w in methods.values()))
            oracle=min(union,key=lambda c:(-score(c)[0],c))
            scores['oracle']=list(score(oracle))
            display_rng=np.random.default_rng(seed+1)
            picks={}
            for name,weights in methods.items():
                choices=list(weights)
                probs=np.asarray(list(weights.values()),float)
                picks[name]=choices[display_rng.choice(len(choices),p=probs/probs.sum())]
            picks['oracle']=oracle
            if k==len(pool):
                assert np.ptp([v[0] for v in scores.values()])<1e-9
            row=dict(source=source,k=k,n=len(pool),pool=[ids[i] for i in pool],scores=scores,
                example={name:[ids[pool[i]] for i in c] for name,c in picks.items()},
                exact=math.comb(len(pool),k)<=CFG['max_exact'],
                counts={name:len(w) for name,w in methods.items()},oracle_searched=len(union))
            row['draws']=len(methods['random']) if row['exact'] else CFG['mc']
            result['experiments'].append(row)
            if k==4 and len(local)==2 and min(Counter(labels).values())>=2 and r['eligibility_flags']['S3']:
                gain=np.zeros(3)
                for choice,w in methods['opening'].items():
                    halves=[[i for i in choice if labels[i]==reg] for reg in sorted(local)]
                    if any(len(a)!=2 for a in halves):
                        raise ValueError('Invalid 2+2 allocation')
                    side=np.maximum(score(halves[0])[:3],score(halves[1])[:3])
                    gain+=w*(np.asarray(score(choice)[:3])-side)
                result['complement'].append(dict(source=source,gain=gain.tolist()))
    return result


def sample_job(job):
    import traceback
    house,version,resume=job
    parsed=read(OUT/'cache/rooms'/(house+'.json.gz'))
    key=version+parsed.get('key','')
    path=OUT/'cache/visibility'/(house+'.json.gz')
    if resume and path.exists() and read(path).get('key')==key:
        return house,'cached'
    rows={}
    failures=[]
    for r in parsed['rows']:
        try:
            rows[r['uid']]=sample_room(r)
        except Exception:
            msg=traceback.format_exc()
            failures.append((r['uid'],msg))
            rows[r['uid']]=dict(status='geometry_failure',error=msg,single=[],experiments=[],complement=[])
    save(path,dict(key=key,rows=rows,failures=failures))
    return house,'ok' if not failures else str(failures)

