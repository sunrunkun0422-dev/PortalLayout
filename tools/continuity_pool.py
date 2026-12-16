"""Generate candidates once per room, never pass annotations to the generator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from portallayout.continuity_evidence import pool,probe,records
from portallayout.continuity_evidence.records import (
    ROOT, SEEDS, sample, signal, read, save, digest,data)
from portallayout.continuation.inputs import public


def build(job):
    stage,u=job
    source='four' if stage=='pairs' else stage
    s=sample(u,source)
    obs=public(s)
    if stage=='pairs':
        archive=read(ROOT/'pairs'/(u+'.json'))
        if archive['ids']!=s['view_ids'].tolist():
            raise ValueError('Different views')
    hashes={}
    for seed in SEEDS:
        path=ROOT/'pools'/stage/str(seed)/(u+'.json')
        if not path.exists():
            x=signal(u,source,seed,s)
            coeff=read(ROOT/f'probe_{seed}.json')
            rows=(pool.partition_pool(archive['predictions']) if stage=='pairs'
                  else pool.generate(obs,x['depth']))
            hits=pool.terms(obs,x,coeff,rows)
            data._atomic_npz(path.with_suffix('.npz'),dict(hits=hits))
            save(path,dict(pool=rows,ids=s['view_ids'].tolist(),sha=pool.fingerprint(rows,hits)))
        hashes[seed]=digest(path)
    return u,hashes


def main(stage,workers):
    source='four' if stage=='pairs' else stage
    ids=read(ROOT/'signal_contract.json')['stages'][source]
    files=[Path(__file__),*[Path(m.__file__) for m in (pool,probe,records,pool.geometry)],
           ROOT/'probe_contract.json',*[ROOT/f'probe_{seed}.json' for seed in SEEDS]]
    if stage=='pairs':
        files.append(ROOT/'pairs_done.json')
    stamp={p.name:digest(p) for p in files}
    marker=ROOT/'pools'/stage/'contract.json'
    if marker.exists() and read(marker)!=stamp:
        raise ValueError('Changed pool contract')
    save(marker,stamp)
    ledger={}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n,(uid,item) in enumerate(ex.map(build,[(stage,u) for u in ids]),1):
            ledger[uid]=item
            if n%40==0 or n==len(ids):
                print(stage,n,len(ids),flush=True)
    save(marker.parent/'index.json',ledger)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['main','pairs'])
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    for stage in (['pairs'] if args.mode=='pairs' else ['calibration','four','all','extended']):
        main(stage,args.workers)
