from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import sys

import numpy as np

from common import ROOT, OUT, HERE, PROJECT, read, save, write_rows


def field_audit(jobs):
    census=Counter(); repeated=defaultdict(list); known={}; errors=[]
    for h,s in jobs:
        try:
            annot=read(ROOT/h/'zind_data.json')
        except (OSError,ValueError) as err:
            errors.append(dict(house=h,reason=str(err)))
            continue
        for f,rooms in annot.get('merger',{}).items():
            for r,parts in rooms.items():
                uid='/'.join([h,f,r])
                covered=0
                for part,panos in parts.items():
                    has_opening_field=False
                    for pid,p in panos.items():
                        role={True:'primary',False:'secondary'}.get(p.get('is_primary'),'unknown')
                        def record(field,state):
                            census[s,role,field,state]+=1
                        for k in ['floor_plan_transformation','camera_height','is_primary','is_inside','image_path']:
                            record(k,'present' if p.get(k) is not None else 'missing')
                        for field in ('layout_raw','layout_complete','layout_visible'):
                            layout=p.get(field)
                            record(field,'present' if isinstance(layout,dict) else 'missing')
                            for key in ('vertices','openings','doors','windows','internal'):
                                value=(layout or {}).get(key)
                                state='missing' if value is None else 'nonempty' if value else 'empty'
                                record(field+'.'+key,state)
                            if field=='layout_raw' and isinstance((layout or {}).get('openings'),list):
                                has_opening_field=True
                        if p.get('checksum'):
                            repeated[p['checksum']].append('/'.join([uid,part,pid]))
                    covered+=has_opening_field
                known[uid]=covered==len(parts) and bool(parts)
    write_rows(OUT/'statistics/field_census.csv',[dict(split=s,role=role,field=field,state=state,count=n)
        for (s,role,field,state),n in sorted(census.items())])
    write_rows(OUT/'logs/repeated_checksums.csv',[dict(checksum=k,observations=len(v),ids=json.dumps(v))
        for k,v in repeated.items() if len(v)>1])
    save(OUT/'logs/field_audit.json',dict(houses=len(jobs),house_errors=errors,known_opening_rooms=sum(known.values()),
        unknown_opening_rooms=sum(not v for v in known.values()),duplicate_checksum_groups=sum(len(v)>1 for v in repeated.values())))
    return known


def coordinate_replay():
    from parse_zind import matrix,transformed
    from importlib.util import module_from_spec,spec_from_file_location
    folder=PROJECT.parent/'zind/code'
    if not (folder/'transformations.py').exists():
        return dict(status='official_code_unavailable')
    # The official module uses an absolute import of its own utils module.
    prev=sys.modules.pop('utils',None);sys.path.insert(0,str(folder))
    shim='float' not in vars(np)
    if shim: np.float=float
    try:
        spec=spec_from_file_location('zind_official_transform',folder/'transformations.py')
        mod=module_from_spec(spec);spec.loader.exec_module(mod)
    finally:
        if shim: del np.float
        sys.path.pop(0);sys.modules.pop('utils',None)
        if prev is not None:sys.modules['utils']=prev
    evidence=read(OUT/'preflight/checks.json')
    n=0;err=0.
    for record in evidence['rooms']:
        data=read(ROOT/record['house']/'zind_data.json')
        for rooms in data['merger'].values():
            for parts in rooms.values():
                for obs in parts.values():
                    for p in obs.values():
                        points=np.array([[0.,0.],[1.,0.],[0.,1.]]+p.get('layout_raw',{}).get('vertices',[]))
                        m=matrix(p,None)
                        if m is None: continue
                        official=mod.Transformation2D.from_zind_data(p['floor_plan_transformation']).to_global(points.copy())
                        err=max(err,float(np.max(abs(official-transformed(points,m)))))
                        n+=1
    assert err<1e-9
    return dict(status='passed',panos=n,max_floor_xy_error=err)


def legacy_regression():
    from importlib.util import module_from_spec,spec_from_file_location
    lib=HERE.parent/'polylayout_0528_split07/random_sampling'
    if not (lib/'training_rooms.json').exists():
        return
    spec=spec_from_file_location('legacy_zind_train',lib/'count_training_rooms.py')
    mod=module_from_spec(spec);spec.loader.exec_module(mod)
    observed=mod.count_training_rooms(ROOT)
    save(OUT/'preflight/legacy_replay.json',dict(identical=observed==read(lib/'training_rooms.json'),replay=observed))



def release_reconciliation(df):
    label_file=PROJECT.parent/'zind/room_shape_simplicity_labels.json'
    local=set(df.uid)
    no_primary=df.loc[df.primary==0,'uid'].tolist()
    info=dict(local_rooms=len(local),reference_rooms=22484,rooms_with_primary=int((df.primary>0).sum()),
              rooms_without_primary=no_primary,partial_rooms=int(df.parts.sum()),official_annotator_spaces=29410)
    if label_file.is_file():
        labels=read(label_file)
        # Keys are HOUSE_floor_NN_complete_room_NN_partial_room_NN_pano_NN.
        label_rooms=set()
        label_parts=set()
        for key in labels:
            h,rest=key.split('_',1)
            f,rest=rest.split('_complete_room_',1)
            r,rest=rest.split('_partial_room_',1)
            pr,_=rest.split('_pano_',1)
            uid='/'.join([h,f,'complete_room_'+r])
            label_rooms.add(uid)
            label_parts.add(uid+'/partial_room_'+pr)
        info.update(label_panos=len(labels),label_rooms=len(label_rooms),label_partials=len(label_parts),
                    raw_only_rooms=sorted(local-label_rooms),label_only_rooms=sorted(label_rooms-local))
    save(OUT/'statistics/release_reconciliation.json',info)
    return info
