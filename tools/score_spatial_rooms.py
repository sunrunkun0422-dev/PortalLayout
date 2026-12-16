"""Calibrate only on source houses. Evaluate frozen predictions without training."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch

if __name__=='__main__' and torch.cuda.is_available():
    torch.cuda.init()

import numpy as np
from experiments.polylayout_continuation import evaluate, train
from portallayout.continuation import verify, scoring
from portallayout.continuation.inputs import ROOT, groups, old, load, save, read, windows, digest, SEEDS


def infer(model, samples, device):
    buckets = {}
    for uid,sample in samples.items():
        for i,index in enumerate(windows(sample)):
            buckets.setdefault(len(index),[]).append((uid,i,index))
    depths = {uid:np.empty_like(s['near'],dtype=np.float32) for uid,s in samples.items()}
    for group in buckets.values():
        for i in range(0,len(group),32):
            jobs = group[i:i+32]
            items = [{k:samples[uid][k][idx] for k in old.INPUTS} for uid,_,idx in jobs]
            d,_=train.predict(model,old.to_tensors(items,old.INPUTS,device),32)
            for (uid,anchor,_), pred in zip(jobs,d):
                if len(depths[uid])<=4:
                    depths[uid][:]=pred
                else:
                    depths[uid][anchor]=pred[0]
    return depths


def score(folder, samples, model, sha, minimum, mode, pool, device):
    path=folder.with_suffix('.json')
    contract=dict(model=sha,minimum=minimum,mode=mode,files={p.name:digest(p) for p in
                  [Path(m.__file__) for m in (verify,scoring)]+[Path(__file__)]},
                  ids={u:s['view_ids'].tolist() for u,s in samples.items()})
    if path.exists():
        previous=read(path)
        if previous['contract']!=contract:
            raise ValueError('Score contract changed '+str(path))
        return previous['rows']
    depths=infer(model,samples,device) if model is not None else {}
    jobs=((u,s,depths.get(u),minimum,mode) for u,s in samples.items())
    rows=dict(pool.map(scoring.job,jobs,chunksize=3))
    save(path,dict(contract=contract,rows=rows))
    print(folder.name,len(rows),flush=True)
    return rows


def main(stage,protocol,device,workers):
    g=groups()
    ids=g['calibration' if stage=='calibrate' else 'test']
    if stage=='calibrate' and protocol!='four':
        raise ValueError('Predeclared calibration uses the four-camera source subset')
    samples={u:load(u,protocol) for u in ids}
    folder=ROOT/stage/protocol
    models=evaluate.frozen_models(old.ROOT,[f'T2_{s}' for s in SEEDS])
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        if stage=='calibrate':
            choices={}
            for minimum in (1,2):
                runs=[]
                for seed in SEEDS:
                    key=f'T2_{seed}'
                    model=evaluate.load_model(old.ROOT,key,device)
                    runs.append(score(folder/f'votes_{minimum}_{seed}',samples,model,models[key]['sha256'],
                                      minimum,'calibrate',pool,device))
                choices[minimum]=scoring.gate(runs)
            ok = [k for k,v in choices.items() if v['protected'] and v['improved']]
            chosen=min(ok,key=lambda k:choices[k]['stats']['adaptive']['false_extension']) if ok else 2
            result=dict(choices=choices,minimum=chosen,training_allowed=bool(ok))
            save(ROOT/'gate.json',result)
            print(result)
            return
        minimum=read(ROOT/'gate.json')['minimum']
        if stage=='frozen':
            score(folder/'controls',samples,None,'static',minimum,'controls',pool,device)
            for seed in SEEDS:
                key=f'T2_{seed}'
                model=evaluate.load_model(old.ROOT,key,device)
                for mode in (['frozen','nearest'] if protocol=='all' else ['frozen']):
                    score(folder/f'{mode}_{seed}',samples,model,models[key]['sha256'],minimum,mode,pool,device)
        else:
            from portallayout.continuation.learning import load_frozen, ARMS
            for seed in SEEDS:
                for key in ARMS:
                    model,sha=load_frozen(key,seed,device)
                    score(folder/f'{key}_{seed}',samples,model,sha,minimum,
                          'combined' if key=='combined' else 'network',pool,device)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['calibrate','frozen','learned'])
    parser.add_argument('protocol',choices=['four','all'])
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    main(args.stage,args.protocol,args.device,args.workers)
