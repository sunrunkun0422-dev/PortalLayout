"""Verify paired near/far proposals against *independent* per-station evidence."""
import numpy as np
from scipy.optimize import least_squares
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from experiments.polylayout_four_view import radial
from experiments.polylayout_continuation import geometry, topology
from portallayout.continuation.inputs import public


def targets(near, far, truth, valid):
    n, f = abs(near-truth), abs(far-truth)
    active = valid & (far-near >= .5)
    return (active & (n <= .25) & (f >= .5),
            active & (f <= .25) & (n >= .5),
            active & (n >= .5) & (f >= .5))


def votes(obs, points, source, nearest=False):
    """One vote per translated station. Occluded and ambiguous projections abstain."""
    centers, rays = obs['centers'], obs['rays']
    count = rays.shape[1]
    delta = points[:,None,:]-centers
    distance = np.linalg.norm(delta,axis=-1)
    az = np.arctan2(delta[...,1],delta[...,0])
    base = np.arctan2(rays[:,0,1],rays[:,0,0])
    handed = np.sign(np.linalg.det(rays[:,:2,:]))
    col = np.rint((az-base)*handed*count/(2*np.pi)).astype(int)
    index = (col[:,:,None]+np.arange(-1,2))%count
    station = np.arange(len(centers))[None,:,None]
    near = np.median(obs['near'][station,index],axis=-1)
    far = np.median(obs['far'][station,index],axis=-1)
    tol = np.maximum(.25,.05*distance)
    baseline = np.linalg.norm(centers[source,None]-centers,axis=-1)
    eligible = (baseline >= .05) & (distance>.05)
    if nearest:
        eligible &= baseline.argsort(axis=1,kind='stable').argsort(axis=1) <= 3
    wall = eligible & (abs(near-distance)<=tol) & (abs(far-distance)<=tol)
    free = eligible & (np.minimum(near,far)>distance+tol)
    return wall.sum(1), free.sum(1)


def verify(obs, depth, minimum=1, nearest=False):
    near,far = obs['near'],obs['far']
    candidate = (far-near>=.5) & (depth-near>=.5)
    view, col = np.where(candidate)
    traces = {}
    for label, values in [('near',near),('far',far)]:
        pts = obs['centers'][view]+obs['rays'][view,col]*values[view,col,None]
        wall, free = votes(obs,pts,view,nearest)
        for suffix, value in [('wall',wall),('free',free)]:
            traces[label+'_'+suffix] = np.zeros_like(depth,dtype=np.int16)
            traces[label+'_'+suffix][view,col] = value
    # Demand consecutive corroborated columns; never fill holes across an unknown ray.
    ok = (traces['near_wall']>=minimum) & (traces['near_free']==0) & (traces['far_wall']==0)
    mask = ok & (np.roll(ok,1,axis=1)|np.roll(ok,-1,axis=1))
    return np.where(mask,near,depth),mask,traces


def fixed_fit(obs, initial, corrected, original):
    """Use exactly the original directions, initialization and bounds. Change targets only."""
    views = [radial._read(dict(v,enclosed=d)) for v,d in zip(geometry._observations(obs),initial)]
    angle = np.angle(radial._axes(views))/4.
    normals,offsets,_ = radial._initial_shape(views,angle)
    start = np.r_[angle,offsets]
    step = max(.4,.5*np.median(np.median(initial.astype(float),axis=1)))
    bounds = np.r_[np.deg2rad(12.),np.full(len(offsets),step)]
    count = min(96,initial.shape[1])
    ids = np.linspace(0,initial.shape[1]-1,count,dtype=int)
    target = corrected[:,ids].ravel()
    rays = np.concatenate([v['r'][ids] for v in views])
    centers = np.repeat(obs['centers'],count,axis=0)
    reg = np.diag(np.r_[.1,np.full(len(offsets),.15)])
    scale = np.sqrt(64./count)

    def evaluate(x):
        d,j = geometry._first_returns(x,normals,centers,rays,3*initial.max()+step)
        return np.r_[scale*(d-target),reg@(x-start)], np.vstack([scale*j,reg])

    opt = least_squares(lambda x:evaluate(x)[0],start,jac=lambda x:evaluate(x)[1],
                        bounds=(start-bounds,start+bounds),loss='soft_l1',f_scale=.2,
                        max_nfev=18,ftol=.002,xtol=.002)
    for alpha in (1.,.5,.25,0.):
        x = start+alpha*(opt.x-start)
        p = Polygon(radial._ring(normals,x[1:])@radial._basis(x[0]).T)
        if p.is_valid and p.area>.01 and all(p.covers(Point(c)) for c in obs['centers']):
            ring = np.asarray(orient(p).exterior.coords[:-1]).tolist()
            return dict(original,polygon=ring,polygons=[ring],
                        parts=[dict(original['parts'][0],polygon=ring)])
    return original


def cost(pred, obs, depth, mask):
    """Score the unmodified rays, plus an independent wall-vote consistency term."""
    if pred['status']!='ok':
        return float('inf')
    p = pred['polygon']
    x = np.asarray(p)
    seg = list(zip(x,np.roll(x,-1,axis=0)))
    ranges = np.stack([np.min([radial._segment_hits(c,r,np.asarray(s)) for s in seg],axis=0)
                       for c,r in zip(obs['centers'],obs['rays'])])
    keep = ~mask
    if not keep.any():
        return float('inf')
    loss = np.minimum(abs(ranges-depth),1.)[keep].mean()
    free = np.minimum(np.maximum(depth-ranges-.1,0),1.)[keep].mean()
    evidence = np.minimum(abs(ranges-obs['near']),1.)[mask].mean() if mask.any() else 0.
    return float(loss + .25*free + .025*evidence + .0005*len(p))


def variants(sample, depth, minimum=1, nearest=False, include_review=True):
    obs = public(sample)
    weight = np.ones_like(depth)
    base = geometry.solve(obs,'T2',depth,weight)
    corrected,mask,traces = verify(obs,depth,minimum,nearest)
    result = {'base':base,'discount':base,'fixed':base,'rebuilt':base,'adaptive':base}
    if include_review:
        result['rectangle'] = topology.reconsider(obs,'T2',depth,weight,base)
    choice = 'base'
    costs = {}
    if base['status']=='ok' and mask.any():
        result['discount'] = geometry.solve(obs,'T2',depth,np.where(mask,.1,1.))
        result['fixed'] = fixed_fit(obs,depth,corrected,base)
        result['rebuilt'] = geometry.solve(obs,'T2',corrected,weight)
        pool = {k:result[k] for k in ('base','discount','fixed','rebuilt')}
        for stride,offset in ((2,0),(2,1),(4,0),(4,2)):
            cols = slice(offset,None,stride)
            thin = {k:v if k in ('centers','ceiling') else v[:,cols] for k,v in obs.items()}
            pool[f'sample_{stride}_{offset}'] = geometry.solve(thin,'T2',corrected[:,cols],weight[:,cols])
        costs = {k:cost(v,obs,depth,mask) for k,v in pool.items()}
        choice = min(costs,key=costs.get)
        result['adaptive'] = pool[choice]
    audit = dict(choice=choice,costs={k:v if np.isfinite(v) else None for k,v in costs.items()},
                 changed=int(mask.sum()),columns=np.argwhere(mask).tolist())
    return result,corrected,audit,traces
