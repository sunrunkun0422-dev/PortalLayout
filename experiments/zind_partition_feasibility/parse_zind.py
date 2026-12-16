import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Point

from common import CFG, PROJECT, ROOT
from geometry import diagonal, iou, manhattan, opening_graph, polygon, shape_stats

sys.path.insert(0,str(PROJECT / 'portallayout/datasets'))
from zind_pair_mining import transform_points, zind_transform_matrix


def positive(v):
    return type(v) in (int,float) and math.isfinite(v) and v>0


def matrix(p,scale):
    t=p.get('floor_plan_transformation') or {}
    try:
        if not positive(t.get('scale')):
            return None
        m=zind_transform_matrix(t)
        if not np.isfinite(m).all():
            return None
        if scale is not None:
            m[:2] *= scale
        return m
    except (TypeError,KeyError,IndexError,ValueError):
        return None


def transformed(xy,m):
    if m is None or xy is None or not len(xy):
        return []
    try:
        a=transform_points(xy,m)
        if np.isfinite(a).all():
            return a.tolist()
    except (TypeError,IndexError,ValueError):
        pass
    return []


def image_state(path):
    if path is None or not path.is_file():
        return 'missing'
    try:
        with Image.open(path) as im:
            im.load()
        return 'readable'
    except (OSError,ValueError) as e:
        return 'decode_error:'+str(e)


def room_record(h,f,r,parts,scale,split):
    errors=[]
    def log(reason,entity):
        errors.append([reason,entity])
    metric=positive(scale)
    scale=scale if metric else None
    if not metric:
        log('missing_metric_scale',f)
    all_polys={k:[] for k in parts}
    whole=[]
    panos={}
    counts=Counter()
    wdos={k:[] for k in ('openings','doors','windows')}
    internal_by_pano={}
    for reg,obs in sorted(parts.items()):
        for pid,p in sorted(obs.items(),key=lambda item:(not item[1].get('is_primary'),item[0])):
            key=pid if pid not in panos else reg+'/'+pid
            if key!=pid:
                log('duplicate_pano_id',key)
            m=matrix(p,scale)
            im=p.get('image_path')
            path=(ROOT/h/im) if im else None
            status=image_state(path)
            if status!='readable':
                log(status,key)
            if m is None:
                log('invalid_pose',key)
            primary=p.get('is_primary')
            record=dict(id=key,region=reg,primary=primary,inside=p.get('is_inside'),image=im,
                checksum=p.get('checksum'),image_status=status,center=m[:2,2].tolist() if m is not None else None,
                rotation=(p['floor_plan_transformation']['rotation'] if m is not None else None),
                camera_height=p.get('camera_height'),transform=p.get('floor_plan_transformation'),
                pose_ok=m is not None,valid=False)
            for field in ('raw','complete','visible'):
                layout=p.get('layout_'+field) or {}
                coords=transformed(layout.get('vertices'),m)
                poly=polygon(coords)
                if poly is None:
                    reason=('missing_layout' if not layout.get('vertices') else 'untransformable' if m is None
                            else 'invalid_polygon')
                    if coords and len(coords)>=3:
                        from shapely.geometry import Polygon
                        from shapely.validation import explain_validity
                        geom=Polygon(coords)
                        reason=('zero_area' if geom.area<=0 else explain_validity(geom).split('[')[0])
                    log(reason+'_'+field,key)
                elif field=='visible':
                    record['visible']=coords
                elif field=='complete':
                    whole.append((not primary,key,poly))
                    internal_by_pano[key]=[transformed(loop,m) for loop in layout.get('internal',[]) or []]
                else:
                    all_polys[reg].append((not primary,key,poly))
                if field!='raw':
                    continue
                for cat in wdos:
                    raw=layout.get(cat) or []
                    counts[cat]+=len(raw)//3
                    if len(raw)%3:
                        log('incomplete_triplet_'+cat,key)
                    for n in range(0,len(raw)-2,3):
                        xy=transformed(raw[n:n+2],m)
                        if len(xy)!=2 or math.dist(*xy)<=1e-12:
                            log('invalid_segment_'+cat,key)
                        else:
                            wdos[cat].append(dict(region=reg,pano=key,xy=xy,height=raw[n+2]))
            panos[key]=record
    def reference(rows,entity):
        if not rows:
            return None,None
        _,pid,ref=min(rows,key=lambda t:t[:2])
        mint=min(iou(ref,p) for _,_,p in rows)
        if mint<CFG['repeat_iou']:
            log('cross_view_conflict',entity)
            return None,mint
        return ref,mint
    g,whole_iou=reference(whole,r)
    regions={}
    local_iou={}
    for k,polys in all_polys.items():
        regions[k],local_iou[k]=reference(polys,k)
    stats=shape_stats(g,metric) if g is not None else {}
    directions,mh=manhattan(g,regions)
    graph=opening_graph(regions,wdos['openings'],g,metric)
    used=[]
    # Prefer a readable image when a center has repeat observations.
    for pid,p in sorted(panos.items(),key=lambda item:(item[1]['image_status']!='readable',not item[1]['primary'],item[0])):
        if not p['pose_ok'] or p['inside'] is not True:
            if p['inside'] is not True:
                log('not_marked_inside',pid)
            continue
        ref=regions[p['region']]
        if ref is None:
            log('missing_assignment_geometry',pid)
            continue
        eps=CFG['epsilon_diagonal']*diagonal(ref)
        if ref.distance(Point(p['center']))>eps:
            log('camera_outside_assigned_region',pid)
            continue
        duplicate=next((q for q in used if math.dist(p['center'],q['center'])<=eps),None)
        if duplicate is not None:
            log('duplicate_center',pid)
            continue
        used.append(p)
        p['valid']=True
    regcounts={k:sum(p['valid'] and p['region']==k for p in panos.values()) for k in parts}
    readable={k:sum(p['valid'] and p['region']==k and p['image_status']=='readable' for p in panos.values()) for k in parts}
    validcuts=[]
    for cut in graph['cuts']:
        for key,by_region in [('counts',regcounts),('readable_counts',readable)]:
            cut[key]=[sum(by_region[k] for k in side) for side in cut['sides']]
        if cut['valid'] and len(cut['edge_ids'])==1:
            validcuts.append(cut)
    if graph['side_openings']:
        for i,s in enumerate(graph['side_openings']):
            if s['status']!='matched':
                log('opening_'+s['status'],str(i))
    n=len(parts)
    flags=dict(S0=n>=2,S1=bool(validcuts),S2=any(min(c['counts'])>=1 for c in validcuts),
        S3=any(min(c['counts'])>=2 for c in validcuts),
        S4=any(min(c['counts'])>=2 and sum(c['counts'])>=5 for c in validcuts),
        S5=any(min(c['counts'])>=3 for c in validcuts),S6=bool(n and min(regcounts.values())>=2),
        S7=metric and any(min(c['readable_counts'])>=2 for c in validcuts))
    if not flags['S1'] and n>=2:
        log('no_valid_single_opening_cut',r)
    source=min(whole,key=lambda t:t[:2])[1] if whole else None
    kind=mh.get('5/0.95',{}).get('kind','M5')
    return dict(house_id=h,floor_id=f,complete_room_id=r,uid='/'.join([h,f,r]),split=split,
        scale_meters_per_coordinate=scale,xy_unit='m' if metric else 'floor_coordinate',partial_room_ids=sorted(parts),
        pano_ids=list(panos),primary_pano_ids=[k for k,p in panos.items() if p['primary'] is True],
        secondary_pano_ids=[k for k,p in panos.items() if p['primary'] is False],
        valid_pano_ids=[p['id'] for p in used],panos=panos,region_pano_counts=regcounts,
        region_to_pano_mapping={k:[pid for pid,p in panos.items() if p['region']==k] for k in parts},
        region_areas={k:p.area if metric and p is not None else None for k,p in regions.items()},
        room_polygon=list(g.exterior.coords) if g is not None else None,
        region_polygons={k:list(p.exterior.coords) if p is not None else None for k,p in regions.items()},
        internal=internal_by_pano.get(source,[]),whole_min_repeat_iou=whole_iou,raw_min_repeat_iou=local_iou,
        raw_wdo_counts=dict(counts),raw_wdo=wdos,graph=graph,geometry=stats,
        dominant_directions=directions,manhattan=mh,manhattan_type=kind,shared_manhattan=kind=='M1',
        eligibility_flags=flags,anomalies=errors)


def image_signature(h,ann):
    import hashlib
    sig=hashlib.sha256()
    for rooms in ann.get('merger',{}).values():
        for parts in rooms.values():
            for obs in parts.values():
                for p in obs.values():
                    name=p.get('image_path') or ''
                    try:
                        s=(ROOT/h/name).stat()
                        sig.update(str((name,s.st_size,s.st_mtime_ns)).encode())
                    except OSError:
                        sig.update(('missing:'+name).encode())
    return sig.hexdigest()

