"""Separate discrimination of geometric continuity from endpoint reliability."""
import numpy as np
from sklearn.metrics import average_precision_score
from portallayout.continuity_evidence.records import (
    ROOT, groups, sample, signal, label_path, read_npz, read, save, SEEDS)
from portallayout.continuity_evidence.probe import FEATURES,features,predict


def metrics(y,p):
    y=y.astype(bool)
    positive=p>=.5
    tp=int((positive & y).sum())
    def ratio(a,b):
        return float(a/b) if b else None
    n=len(y)
    if not n:
        return dict(n=0)
    bins=np.minimum(9,(p*10).astype(int))
    error=np.bincount(bins,weights=y.astype(float)-p)
    order=np.argsort(-abs(p-.5),kind='stable')
    wrong=(positive!=y)[order]
    risk={str(q):float(wrong[:max(1,n*q//100)].mean()) for q in (25,50,75,90,100)}
    return dict(n=n,positives=int(y.sum()),precision=ratio(tp,positive.sum()),
        recall=ratio(tp,y.sum()),false_extension=ratio((positive&~y).sum(),(~y).sum()),
        truncation=ratio((~positive&y).sum(),y.sum()),
        ap=float(average_precision_score(y,p)) if y.any() and not y.all() else None,
        ece=float(abs(error).sum()/n),risk=risk)


def masks(s,labels):
    y=labels['y']
    seam=np.broadcast_to(np.minimum(np.arange(y.shape[1]),np.arange(y.shape[1])[::-1])<8,y.shape)
    support=s['visibility_count']
    positive=y==1
    width=labels['width']
    result={'all':y>=0,'seam':seam,'middle':~seam,'weak':support<=2,
            'strong':support>2,'occluded':support<len(y),'unblocked':support==len(y),
            'both_bad':(abs(s['near']-s['gt'])>=.5)&(abs(s['far']-s['gt'])>=.5),
            'close':labels['distance']<=3,'distant':labels['distance']>3,
            'narrow':positive&(width>0)&(width<1),
            'normal':positive&(width>=1)&(width<2),'wide':positive&(width>=2)}
    return {k:v[y>=0] for k,v in result.items()}


def study(stage):
    g=groups()
    ids=g['calibration' if stage=='calibration' else 'hidden_test']
    cohorts={}
    arrays=[]
    for u in ids:
        s=sample(u,stage)
        truth=read_npz(label_path(u,stage))
        y=truth['y']
        for k,a in masks(s,truth).items():
            cohorts.setdefault(k,[]).append(a)
        arrays.append((u,s,y))
    cohorts={k:np.concatenate(a) for k,a in cohorts.items()}
    y=np.concatenate([y[y>=0] for _,_,y in arrays])
    rows={}
    for seed in SEEDS:
        coeff=read(ROOT/f'probe_{seed}.json')
        scores={}
        aps={}
        for u,s,label in arrays:
            x=signal(u,stage,seed,s)
            F=features(s,x)
            values={k:predict(F,coeff,k) for k in FEATURES}
            values.update(raw_opening=s['prob'],raw_interface=x['separate'],raw_mix=x['mix'],
                          raw_far=x['combined'][...,1],raw_boundary=x['boundary'])
            valid=label>=0
            gt=label[valid]
            aps[u]={}
            for k,v in values.items():
                p=v[valid]
                scores.setdefault(k,[]).append(p)
                aps[u][k]=float(average_precision_score(gt,p)) if len(np.unique(gt))==2 else None
        stats={}
        for k,parts in scores.items():
            values=np.concatenate(parts)
            stats[k]={name:metrics(y[mask],values[mask]) for name,mask in cohorts.items()
                      if name=='all' or k in ('combined','controlled','reliable','backbone')}
        rows[seed]=dict(scores=stats,ap=aps)
        print(stage,seed,len(y),int(y.sum()),flush=True)
    save(ROOT/f'discrimination_{stage}.json',rows)
