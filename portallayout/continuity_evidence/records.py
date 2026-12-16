"""Annotations are constructed separately from inference and never enter the selector."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from experiments.polylayout_continuation import data
from portallayout.continuation.inputs import ROOT as PREVIOUS, dataset, load, groups, read, save, digest, SEEDS

OUT = PREVIOUS.parents[2]/'continuity_evidence'
ROOT = OUT/'runs/study'


@lru_cache(None)
def index():
    with (dataset.MANIFEST/'room_index.jsonl').open() as f:
        return {r['uid']:r for r in map(json.loads,f)}


def room(uid):
    entry=index()[uid]
    with (dataset.MANIFEST/'all_rooms.jsonl').open('rb') as stream:
        stream.seek(entry['offset'])
        row=json.loads(stream.read(entry['length']))
        assert row['uid']==uid
        return row


def read_npz(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def sample(uid,stage):
    return load(uid,'all' if stage=='all' else 'four')


def signal(uid,stage,seed,s):
    p=ROOT/'signals'/stage/str(seed)
    path=p/(uid+'.npz')
    if digest(path)!=signal_index(stage,seed)[uid]:
        raise RuntimeError('Signal changed '+uid)
    x=read_npz(path)
    np.testing.assert_array_equal(s['view_ids'],x.pop('ids'))
    return x


@lru_cache(None)
def signal_index(stage,seed):
    return read(ROOT/'signals'/stage/str(seed)/'index.json')


def labels(s,raw):
    shape=s['gt'].shape
    y=np.full(shape,-1,np.int8)
    width=np.zeros(shape,np.float32)
    distance=np.zeros(shape,np.float32)
    if raw['raw_wdo_counts'].get('openings',0):
        for i,(pid,c,rays) in enumerate(zip(s['view_ids'],s['centers'],s['rays'])):
            region=raw['panos'][pid]['region']
            local=raw['region_polygons'].get(region)
            if not data._inside(local,c):
                continue
            sides=[p for p in raw['graph']['side_openings'] if p['region']==region]
            y[i]=data._continuation(c,rays,s['gt'][i],s['valid'][i],local,sides)
            wall=data._hits(c,rays,data._edges(local))
            distance[i]=wall
            y[i,(y[i]==1)&(s['gt'][i]-wall<.5)]=-1
            for p in sides:
                if p['status']=='matched':
                    a,b=np.array(p['xy'])
                    hit=data._hits(c,rays,[p['xy']])
                    width[i,(y[i]==1)&(abs(hit-wall)<=.25)]=np.linalg.norm(a-b)
    return dict(y=y,width=width,distance=distance)


def label_path(uid,stage):
    return ROOT/'annotations'/stage/(uid+'.npz')


def prepare_labels():
    for stage,ids in read(ROOT/'signal_contract.json')['stages'].items():
        total=np.zeros(3,dtype=int)
        for uid in ids:
            path=label_path(uid,stage)
            if not path.exists():
                data._atomic_npz(path,labels(sample(uid,stage),room(uid)))
            total+=np.bincount(read_npz(path)['y'].ravel()+1,minlength=3)
        print('unknown stop continue',stage,total,flush=True)
