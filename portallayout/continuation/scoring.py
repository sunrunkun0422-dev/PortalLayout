"""Common ray denominators and room metrics, outside the inference boundary."""
import numpy as np
from shapely.geometry import Polygon
from experiments.polylayout_continuation import geometry
from portallayout.continuation.inputs import public
from portallayout.continuation.verify import variants, targets


def ray_metrics(s,d):
    valid,gt = s['valid'],s['gt']
    near,far,_ = targets(s['near'],s['far'],gt,valid)
    result = {}
    for name,mask,event in [('false_extension',near,d-gt>.5), ('retention',far,abs(d-gt)<=.25),
                            ('extreme',valid,d-gt>2.)]:
        n = int(mask.sum())
        count = int((event & mask).sum())
        result[name] = count/n if n else None
        result[name+'_counts'] = [count,n]
    return result


def metrics(sample, pred):
    scores = geometry.score(pred,sample)
    gt = Polygon(sample['polygon'])
    external = None
    if scores['iou2d'] is not None:
        shape = geometry.evaluation._polygon(pred)
        external = shape.difference(gt.buffer(.25)).area/gt.area
    keys = ['iou2d','boundary_f1','weak_wall_recall','worst_region_coverage','missing_area_ratio']
    return dict(status=scores['score_status'],external=external, polygons=pred.get('polygons',[]),
                **{k:scores.get(k) for k in keys})


def job(args):
    uid, sample, depth, minimum, mode = args
    if mode == 'controls':
        return uid,{k:metrics(sample,geometry.solve(public(sample),v)) for k,v in
                    [('extended','B3'),('rule','B4')]}
    raw = ray_metrics(sample,depth)
    if mode=='network':
        return uid,dict(base=dict(metrics(sample,geometry.solve(public(sample),'T2',depth)),**raw))
    preds,corrected,audit,_ = variants(sample,depth,minimum,mode=='nearest',mode=='frozen')
    revised = ray_metrics(sample,corrected)
    rows,cache = {},{}
    for name,pred in preds.items():
        if id(pred) not in cache:
            cache[id(pred)] = metrics(sample,pred)
        rows[name] = dict(cache[id(pred)],**(revised if name in ('fixed','rebuilt','adaptive') else raw))
    rows['audit']=audit
    return uid,rows


def mean(rows,key):
    values=[row[key] for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def gate(runs):
    stats = {}
    for name in ('base','adaptive'):
        rows = [v[name] for run in runs for v in run.values()]
        stats[name]={k:mean(rows,k) for k in ['iou2d','weak_wall_recall','false_extension','retention','extreme','external']}
        stats[name]['missing'] = sum(r['iou2d'] is None for r in rows)
    ref,alt=stats.values()
    protect = (not alt['missing'] and not ref['missing'] and
               all(alt[k]>=ref[k]-.01 for k in ('retention','weak_wall_recall')))
    return dict(stats=stats, protected=protect, improved=alt['false_extension']<ref['false_extension'])
