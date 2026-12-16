"""Cache only the model outputs. No annotation is passed to a network."""
from pathlib import Path
import fcntl
import torch
if __name__=='__main__':
    torch.cuda.init()
import numpy as np
from experiments.polylayout_continuation import evaluate, data
from portallayout.continuation import learning, inputs
from portallayout.continuation.inputs import SEEDS, groups, public, windows, old, load, digest, read, save
from tools.continuity_groups import ROOT, PREVIOUS


@torch.inference_mode()
def extract(samples, net, arm):
    output={}
    jobs=[(u,i,idx) for u,s in samples.items() for i,idx in enumerate(windows(s))]
    for start in range(0,len(jobs),32):
        batch=jobs[start:start+32]
        x=[{k:samples[u][k][idx] for k in old.INPUTS} for u,_,idx in batch]
        y=net(old.to_tensors(x,old.INPUTS,"cuda"))
        if arm=="legacy":
            scores={"depth":y['depth']}
        elif arm=="backbone":
            scores={"mix":y["q"]}
        elif arm=="interface":
            scores={"separate":y["interface"].sigmoid()}
        elif arm=="shifted":
            scores={"shifted":y["interface"].sigmoid()}
        else:
            scores={arm:y['classes'].softmax(-1)}
            if arm=="combined":
                scores["boundary"]=y["interface"].sigmoid()
        for key,t in scores.items():
            for (uid,i,_),arr in zip(batch,t.cpu().numpy()):
                row=output.setdefault(uid,{})
                n=len(samples[uid]["centers"])
                if n==4:
                    row[key]=arr
                else:
                    if key not in row:
                        row[key]=np.empty((n,*arr.shape[1:]),arr.dtype)
                    row[key][i]=arr[0]
    return output


def main():
    g=groups()
    freeze=read(old.ROOT/'freeze_main.json')
    stages={"train":g['train'],"calibration":g['calibration'],"four":g["test"],
            "all":g["test"],"extended":g["target_val"]+g["target_train"]}
    stamp=dict(stages=stages,torch=str(torch.__version__),files={p.name:digest(p) for p in
        [Path(__file__),Path(inputs.__file__),Path(learning.__file__),PREVIOUS/'freeze.json',
         PREVIOUS/'views.json',old.ROOT/'freeze_main.json',old.ROOT/'data_audit.json',
         old.HERE/'model.py',old.HERE/'common.py']})
    marker=ROOT/'signal_contract.json'
    if marker.exists() and read(marker)!=stamp:
        raise ValueError("Signal contract mismatch")
    save(marker,stamp)
    for stage,ids in stages.items():
        samples={u:load(u,'all' if stage=='all' else 'four') for u in ids}
        for seed in SEEDS:
            folder=ROOT/'signals'/stage/str(seed)
            done=folder/'index.json'
            if done.exists():
                if any(digest(folder/(u+'.npz'))!=v for u,v in read(done).items()):
                    raise ValueError('Changed cache')
                continue
            results={u:dict(ids=s['view_ids']) for u,s in samples.items()}
            key=f'T2_{seed}'
            assert digest(old.ROOT/'models'/key/'best.pt')==freeze[key]['sha256']
            for arm in ('legacy',*learning.ARMS):
                net=(evaluate.load_model(old.ROOT,key,"cuda") if arm=="legacy"
                     else learning.load_frozen(arm,seed,"cuda")[0])
                for u,record in extract(samples,net,arm).items():
                    assert all(np.isfinite(v).all() for v in record.values())
                    results[u].update(record)
                print(stage,seed,arm,len(results),flush=True)
            index={}
            for u,r in results.items():
                path=folder/(u+'.npz')
                path.parent.mkdir(parents=True,exist_ok=True)
                data._atomic_npz(path,r)
                index[u]=digest(path)
            save(done,index)
    save(ROOT/"signals_done.json",dict(contract=digest(marker)))

if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'signals.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
