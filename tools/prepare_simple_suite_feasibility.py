"""Select whole residential floors by source room geometry before running frozen inference."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from shapely.geometry import Polygon

from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.opening_benchmark.data import stable_order
from portallayout.utils.room_feature_cache import content_hash
from tools.prepare_floor_feasibility import CONTROL, DEFAULT as PREVIOUS, freeze, review_pack

DEFAULT = Path('outputs/simple_suite_feasibility_20261124')
SIMPLIFY_PERIMETER_FRACTION = .0025
ANGLE_TOLERANCE_DEG = 10.
LABEL_SOURCE = 'zillow/zind@0a856dbad902feba6bb14509b90c60b25f732669'
STRICT = 'regular_all_views_simple'
REGULAR = 'regular_with_complex_views'
WHOLE = 'single_storey_one_exception'
LOW_CORNER = 'single_storey_low_corner'
VERTICAL_SPACE = re.compile(r'\b(?:stairs?|staircase|stairway|stairwell|loft|mezzanine|atrium|split[ -]level)\b', re.I)
ROLES = ('development','calibration','audit')


def classify_outline(layout):
    """Shape of the complete room, independent of horizontal rotation and scale."""
    if not isinstance(layout,dict):
        return None
    try:
        xy=np.asarray(layout.get('vertices'),dtype=float)
        if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all():
            return None
        polygon=Polygon(xy)
        if not polygon.is_valid or polygon.is_empty or polygon.area<=0:
            return None
        simplified=polygon.simplify(SIMPLIFY_PERIMETER_FRACTION*polygon.length,preserve_topology=True)
        points=np.asarray(simplified.exterior.coords)[:-1]
        edges=np.roll(points,-1,axis=0)-points
        lengths=np.linalg.norm(edges,axis=1)
        if not len(edges) or np.any(lengths==0): return None
        direction=edges/lengths[:,None]
        turns=np.degrees(np.arccos(np.clip((direction*np.roll(direction,1,axis=0)).sum(axis=1),-1,1)))
        effective=turns[turns>ANGLE_TOLERANCE_DEG]
        right=bool(np.all(np.abs(effective-90)<=ANGLE_TOLERANCE_DEG))
        return dict(corners=len(effective),regular=bool(len(effective) in (4,6) and right))
    except (ValueError,TypeError):
        return None


def describe_room(house,fid,rid,partials,labels):
    views=[]
    incomplete=False
    for sid,panos in partials.items():
        if not isinstance(panos,dict) or not panos:
            incomplete=True
            continue
        for pid,view in panos.items():
            key='_'.join((house,fid,rid,sid,pid))
            if not isinstance(view,dict): view={}
            views.append((view,labels.get(key)))
    outlines=[classify_outline(v.get('layout_complete')) for v,_ in views]
    internal=[(v.get('layout_complete') or {}).get('internal') for v,_ in views]
    flags=[v.get('is_ceiling_flat') for v,_ in views]
    states=[s for _,s in views]
    reasons=[]
    if len(partials)>1: reasons.append('merged_partial_spaces')
    if any(x is False for x in flags): reasons.append('nonflat_ceiling')
    if any(o and not o['regular'] for o in outlines): reasons.append('irregular_outline')
    if any(bool(x) for x in internal): reasons.append('interior_obstruction')
    missing=[]
    if not views or incomplete: missing.append('view_inventory')
    if any(o is None for o in outlines): missing.append('complete_outline')
    if any(type(x) is not bool for x in flags): missing.append('ceiling_state')
    if any(x is None for x in internal): missing.append('interior_annotation')
    if any(type(s) is not bool for s in states): missing.append('occlusion_label')
    return dict(room=rid,views=len(views),parts=len(partials),multi_view=len(views)>1,
        complex_reasons=reasons,missing=missing,
        occluded_views=sum(s is False for s in states),unknown_occlusion_views=sum(type(s) is not bool for s in states),
        unconfirmed_inside_views=sum(v.get('is_inside') is not True for v,_ in views),
        max_corners=max((o['corners'] for o in outlines if o is not None),default=None))


def scan_house(job):
    raw,h,split,labels=job
    source=raw/h/'zind_data.json'
    if not source.is_file():
        return dict(house=h,split=split,status='annotation_missing',floors=[])
    data=source.read_bytes()
    payload=json.loads(data)
    merger=payload.get('merger') or {}
    named_floors=sorted(set(merger)|set(payload.get('redraw') or {}))
    floors=[]
    for fid,rooms in sorted(merger.items()):
        info=[describe_room(h,fid,rid,spaces,labels) for rid,spaces in sorted(rooms.items())]
        scale=(payload.get('scale_meters_per_coordinate') or {}).get(fid)
        floors.append(dict(house_id=h,floor_id=fid,split=split,annotated_floors_in_house=len(named_floors),
            metric_valid=bool(isinstance(scale,(float,int)) and scale>0 and np.isfinite(scale)),
            rooms=len(info),views=sum(x['views'] for x in info),multi_view_rooms=sum(x['multi_view'] for x in info),
            structural_complex_rooms=sum(bool(x['complex_reasons']) for x in info),
            rooms_with_occlusion=sum(x['occluded_views']>0 for x in info),
            unknown_rooms=sum(bool(x['missing']) for x in info),
            affected_rooms=sum(bool(x['complex_reasons'] or x['occluded_views']) for x in info),
            occluded_views=sum(x['occluded_views'] for x in info),
            unconfirmed_inside_views=sum(x['unconfirmed_inside_views'] for x in info),
            details=info))
    return dict(house=h,split=split,status='scanned' if floors else 'no_merger_floors',
                source_sha256=hashlib.sha256(data).hexdigest(),floors=floors)


def inventory(out,raw,workers):
    source=raw.parent/'room_shape_simplicity_labels.json'
    partition=raw.parent/'zind_partition.json'
    binding=dict(label_source=LABEL_SOURCE,labels_sha256=content_hash(source),partition_sha256=content_hash(partition),
        simplify_fraction=SIMPLIFY_PERIMETER_FRACTION,angle_tolerance_deg=ANGLE_TOLERANCE_DEG,
        features='complete_outline_per_view,merged_partial_spaces,nonflat_ceiling,interior_obstruction,vertex_occlusion',
        splits=['train','val'],model_outputs_read=False)
    labels={}
    for key,v in read_json(source).items():
        house=key.partition('_')[0]
        labels.setdefault(house,{})[key]=v
    splits=read_json(partition)
    jobs=[(raw,h,split,labels.get(h,{})) for split in binding['splits'] for h in sorted(splits[split])]
    if len({h for _,h,_,_ in jobs})!=len(jobs): raise ValueError('overlapping official house splits')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        houses=list(pool.map(scan_house,jobs,chunksize=6))
    freeze(out/'inventory.json',dict(binding=binding,houses=houses))
    return houses


def stratum(floor):
    if floor['rooms']<2 or floor['unknown_rooms']:
        return None
    if not floor['structural_complex_rooms']:
        return REGULAR if floor['rooms_with_occlusion'] else STRICT
    if floor['annotated_floors_in_house']!=1 or floor['affected_rooms']!=1:
        return None
    exceptional=next(r for r in floor['details'] if r['complex_reasons'])
    if (exceptional['parts']<=4 and
        not {'nonflat_ceiling','interior_obstruction'}.intersection(exceptional['complex_reasons'])):
        return WHOLE
    return None


def choose_houses(houses,excluded):
    ordered=(STRICT,REGULAR,WHOLE)
    chosen={s:[] for s in ordered}
    for house in houses:
        if house['house'] in excluded: continue
        candidates=[(ordered.index(stratum(f)),f) for f in house['floors'] if stratum(f) is not None]
        if not candidates: continue
        _,f=min(candidates,key=lambda entry:(entry[0],entry[1]['occluded_views'],not entry[1]['metric_valid'],
                   stable_order(123,entry[1]['house_id']+'/'+entry[1]['floor_id'])))
        chosen[stratum(f)].append(f)
    return chosen


def allocate(groups,exposure):
    """Keep the rare strict and whole-house examples in every role; reserve their surplus for development."""
    by_role={r:[] for r in ROLES}
    for name in (STRICT,REGULAR,WHOLE):
        items=groups[name]
        n=len(items)
        if name==REGULAR:
            quotas={r:(n//3+int(i<n%3)) for i,r in enumerate(ROLES)}
        else:
            reserve=int(n>=3)
            quotas=dict(development=n-2*reserve,calibration=reserve,audit=reserve)
        exemplar=None
        if name==WHOLE and items:
            def severity(f):
                room=next(r for r in f['details'] if r['complex_reasons'])
                return (room['parts'],room['max_corners'],room['occluded_views'],stable_order(123,f['house_id']))
            exemplar=min(items,key=severity)['house_id']
        def dev_priority(f):
            # The 0665 published room-pair demo has previously been inspected.
            return not f['metric_valid'] or f['house_id'] in ('0665',exemplar)
        seen={role:Counter() for role in ROLES}
        for f in sorted(items,key=lambda f:(not dev_priority(f),f['split']!='val',stable_order(123,f['house_id']))):
            available=[role for role in ROLES if quotas[role]>0]
            tag=exposure.get(f['house_id'],'outside_controlled_manifest')
            if dev_priority(f):
                if 'development' not in available:
                    raise ValueError('insufficient development places for disclosed known examples')
                role='development'
            else:
                role=min(available,key=lambda r:(seen[r][tag],len(by_role[r]),ROLES.index(r)))
            by_role[role].append((name,f))
            seen[role][tag]+=1
            quotas[role]-=1
    return by_role


def prepare(out,raw,workers):
    from tools.prepare_floor_adjacency_review import prepare as prepare_adjacency
    raw=raw.resolve()
    houses=read_json(out/'inventory.json')['houses']
    previous=read_json(PREVIOUS/'house_protocol.json')
    excluded=set(previous['excluded_downstream']+previous['development']+previous['calibration']+previous['audit'])
    exposure={h:r for r,item in read_json(CONTROL/'split_audit.json')['roles'].items() for h in item['house_ids']}
    groups=choose_houses(houses,excluded)
    roles=allocate(groups,exposure)
    house_roles={role:[f['house_id'] for _,f in rows] for role,rows in roles.items()}
    selected=[h for hs in house_roles.values() for h in hs]
    if len(set(selected))!=len(selected) or excluded.intersection(selected) or not all(house_roles.values()):
        raise ValueError('invalid house allocation')
    hashes={h['house']:h['source_sha256'] for h in houses if h['house'] in selected}
    for h,digest in hashes.items():
        if content_hash(raw/h/'zind_data.json')!=digest: raise ValueError('source inventory changed: '+h)
    binding=read_json(out/'inventory.json')['binding']
    if (binding['labels_sha256']!=content_hash(raw.parent/'room_shape_simplicity_labels.json') or
        binding['partition_sha256']!=content_hash(raw.parent/'zind_partition.json')):
        raise ValueError('source simplicity labels or official partition changed')
    fresh=[f for h in houses if h['house'] not in excluded for f in h['floors']]
    single=[f for f in fresh if f['annotated_floors_in_house']==1 and f['rooms']>=2 and not f['unknown_rooms']]
    screening=dict(scanned_houses=len(houses),scanned_floors=sum(len(h['floors']) for h in houses),
        excluded_prior_houses=len(excluded),source_status=dict(Counter(h['status'] for h in houses)),
        fresh_whole_multiroom_single_storey=len(single),whole_no_structural_complexity=sum(not f['structural_complex_rooms'] for f in single),
        whole_one_affected_before_exception_limit=sum(f['affected_rooms']==1 for f in single),
        candidate_floors_by_stratum=dict(Counter(stratum(f) for f in fresh if stratum(f))),
        chosen_houses_by_stratum={s:len(rows) for s,rows in groups.items()},
        inventory_sha256=content_hash(out/'inventory.json'),model_scores_used=False,
        rule=dict(regular='every complete outline has 4 or 6 near-orthogonal turns; one partial space per room; all ceilings flat; no internal obstruction',
                  strict='all room and panorama structural/occlusion fields known and every official view label true',
                  whole_exception='single annotated floor; exactly one affected room; flat and unobstructed throughout; exception has at most four partial spaces',
                  minimum_complete_rooms=2,retain_every_rgb=True,unknown_metric='retained for dimensionless metrics'),
        assignments={role:[dict(stratum=s,**f) for s,f in rows] for role,rows in roles.items()})
    freeze(out/'selection.json',screening)
    freeze(out/'house_protocol.json',dict(seed=123,fit=previous['fit'],selection=house_roles['development'],
        **house_roles,excluded_downstream=sorted(excluded),historical_protocol_sha256=content_hash(PREVIOUS/'house_protocol.json'),
        selection_sha256=content_hash(out/'selection.json'),learned_pose_and_room_weights=None,backbone_exposure='unknown'))
    floors=materialize_floors(out,raw,workers,roles,exposure)
    for role in ROLES:
        review_pack(out,raw,[f for f in floors if f['role']==role],role,sample_size=60 if role=='development' else 400)
    prepare_adjacency(out)
    return floors


def materialize_floors(out,raw,workers,roles,exposure):
    from portallayout.datasets.zind_floor_builder import build_dataset
    selected=[f['house_id'] for members in roles.values() for _,f in members]
    dataset=(out/'floorset').resolve()
    build_dataset(raw,raw.parent/'zind_partition.json',dataset,read_json('configs/zind_floorset_v1.json'),
                  splits=sorted({f['split'] for members in roles.values() for _,f in members}),
                  houses=sorted(selected),workers=workers,resume=True)
    index={(row['house_id'],row['floor_id']):row for row in read_jsonl(dataset/'index/floors.jsonl')}
    floors=[]
    for role,rows in roles.items():
        for group,f in rows:
            h=f['house_id']
            row=index[h,f['floor_id']]
            if (row['complete_room_count']!=f['rooms'] or row['annotated_observation_count']!=f['views'] or
                row['observation_count']!=f['views'] or row['unreadable_count']):
                raise ValueError('whole-floor image/room inventory mismatch: '+h)
            manifest=dataset/row['input_manifest']
            floors.append(dict(role=role,house_id=h,floor_id=f['floor_id'],floor_uid=row['floor_uid'],
                dataset=str(dataset),manifest=str(manifest),manifest_sha256=content_hash(manifest),
                observations=f['views'],annotated_observations=row['annotated_observation_count'],pairs=row['pair_count'],
                rooms=f['rooms'],stratum=group,frontend_exposure=exposure.get(h,'outside_controlled_manifest')))
    freeze(out/'cohort.json',dict(seed=123,raw_root=str(raw),protocol_sha256=content_hash(out/'house_protocol.json'),
        development_reference=None,selection_sha256=content_hash(out/'selection.json'),floors=floors))
    return floors


def low_corner_floor(floor):
    """Prefer simple whole-home geometry even when a second room has an occluded view."""
    if floor['annotated_floors_in_house']!=1 or floor['rooms']<2 or floor['unknown_rooms']:
        return False
    if floor['structural_complex_rooms']>1:
        return False
    return all(room['max_corners']<=10 and room['parts']<=4 and
               not {'nonflat_ceiling','interior_obstruction'}.intersection(room['complex_reasons'])
               for room in floor['details'])


def floor_room_labels(rooms):
    return sorted({str(view.get('label') or '').strip() for parts in rooms.values()
                   for panos in parts.values() for view in panos.values()})


def prepare_low_corner(parent, raw, workers):
    raw=raw.resolve()
    out=parent/'whole_low_corners'
    inventory_file=parent/'inventory.json'
    source=read_json(inventory_file)
    parent_plan=read_json(parent/'cohort.json')
    parent_selection=read_json(parent/'selection.json')
    parent_protocol=read_json(parent/'house_protocol.json')
    if (parent_plan['selection_sha256']!=content_hash(parent/'selection.json') or
        parent_plan['protocol_sha256']!=content_hash(parent/'house_protocol.json') or
        parent_selection['inventory_sha256']!=content_hash(inventory_file)):
        raise ValueError('parent selection, inventory or house protocol changed')
    binding=source['binding']
    if (binding['labels_sha256']!=content_hash(raw.parent/'room_shape_simplicity_labels.json') or
        binding['partition_sha256']!=content_hash(raw.parent/'zind_partition.json')):
        raise ValueError('official partition or view labels changed')
    excluded=set(parent_protocol['excluded_downstream']) | {f['house_id'] for f in parent_plan['floors']}
    selected=[]
    for house in source['houses']:
        if house['house'] in excluded:
            continue
        for floor in house['floors']:
            if not low_corner_floor(floor):
                continue
            annotation=raw/house['house']/'zind_data.json'
            if content_hash(annotation)!=house['source_sha256']:
                raise ValueError('source room inventory changed: '+house['house'])
            rooms=read_json(annotation)['merger'][floor['floor_id']]
            labels=floor_room_labels(rooms)
            if not all(labels) or any(VERTICAL_SPACE.search(label) for label in labels):
                continue
            selected.append(dict(floor,source_room_labels=labels,source_sha256=house['source_sha256']))
    selected.sort(key=lambda f:f['house_id'])
    if not selected:
        raise ValueError('no complete homes satisfy the low-corner screen')
    homes=[f['house_id'] for f in selected]
    freeze(out/'selection.json',dict(inventory_path='../inventory.json', inventory_sha256=content_hash(inventory_file),
        parent_cohort_sha256=content_hash(parent/'cohort.json'),excluded_houses=len(excluded),model_scores_used=False,
        rule=dict(annotated_house_floors=1,minimum_rooms=2,maximum_structural_exceptions=1,maximum_corners=10,
                  maximum_partial_spaces=4,flat_ceilings=True,no_internal_obstructions=True,allow_view_occlusion=True,
                  vertical_room_label_pattern=VERTICAL_SPACE.pattern,all_view_room_labels_known=True),
        assignments={'development':[dict(stratum=LOW_CORNER,**f) for f in selected]}))
    freeze(out/'house_protocol.json',dict(seed=123,fit=parent_protocol['fit'],selection=homes,development=homes,
        calibration=[],audit=[],excluded_downstream=sorted(excluded),selection_sha256=content_hash(out/'selection.json'),
        scope='supplementary development only; no audit or calibration roles'))
    exposure={h:r for r,item in read_json(CONTROL/'split_audit.json')['roles'].items() for h in item['house_ids']}
    return materialize_floors(out,raw,workers,{'development':[(LOW_CORNER,f) for f in selected]},exposure)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--raw-root',type=Path,default=Path('../zind/data'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--stage',choices=('inventory','cohort','whole-homes','all'),default='all')
    args=p.parse_args()
    if args.stage in ('inventory','all'):
        items=inventory(args.root,args.raw_root.resolve(),args.workers)
        print('source houses',len(items),'floors',sum(len(h['floors']) for h in items),flush=True)
    if args.stage in ('cohort','all'):
        floors=prepare(args.root,args.raw_root,args.workers)
        print('frozen floors',dict(Counter(f['role'] for f in floors)),flush=True)
    if args.stage in ('whole-homes','all'):
        floors=prepare_low_corner(args.root,args.raw_root,args.workers)
        print('low-corner whole homes',[(f['house_id'],f['rooms'],f['observations']) for f in floors],flush=True)
