"""Paired logistic probes fitted only on source training rays."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from portallayout.continuity_evidence.records import (
    ROOT, groups, sample, signal, label_path, read_npz, save, SEEDS)

FEATURES=dict(gap=[0],visual=[0,1],backbone=[0,1,2],interface=[0,1,2,3],
              reliable=[0,1,2,4,5],combined=[0,1,2,6,7,8],
              controlled=[0,1,2,6,7],shifted_train=[0,1,2,6,7,9])


def features(s,x):
    return np.stack([s['far']-s['near'],s['prob'],x['mix'],x['separate'],
        x['reliable'][...,1],x['reliable'][...,2],x['combined'][...,1],
        x['combined'][...,2],x['boundary'],x['shifted']],axis=-1).astype(np.float32)


def fit(X,y):
    avg,scale=X.mean(0),np.maximum(X.std(0),1e-6)
    z=np.column_stack([np.ones(len(X)),(X-avg)/scale])
    def objective(w):
        h=z@w
        reg=w.copy()
        reg[0]=0
        return (np.logaddexp(0,h).sum()-y@h+.5*(reg@reg),z.T@(expit(h)-y)+reg)
    opt=minimize(objective,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True,
                 options={'ftol':1e-11,'maxiter':150})
    if not opt.success:
        raise RuntimeError(opt.message)
    beta=opt.x[1:]/scale
    return [float(opt.x[0]-avg@beta),*beta.tolist()]


def predict(F,coeff,key='combined',offset=0):
    sub=F[...,FEATURES[key]].astype(float)
    if offset:
        assert key=='combined'
        sub[...,-1]=np.roll(sub[...,-1],offset,axis=1)
    return expit(sub@np.array(coeff[key][1:])+coeff[key][0])


def train():
    # One immutable population for all probe variants.
    ids=groups()['train']
    inputs={u:sample(u,'train') for u in ids}
    labels={u:read_npz(label_path(u,'train'))['y'] for u in ids}
    target=np.concatenate([a[a>=0] for a in labels.values()]).astype(float)
    for seed in SEEDS:
        path=ROOT/f'probe_{seed}.json'
        if path.exists():
            continue
        observations=np.concatenate([features(s,signal(u,'train',seed,s))[labels[u]>=0]
                                     for u,s in inputs.items()]).astype(float)
        result={}
        for key,cols in FEATURES.items():
            result[key]=fit(observations[:,cols],target)
            print(seed,key,len(target),flush=True)
        save(path,result)
