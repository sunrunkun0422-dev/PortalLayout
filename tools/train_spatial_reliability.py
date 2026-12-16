"""Resumable controlled training on annotated houses only."""
import fcntl
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing as mp
from pathlib import Path
import torch
if __name__=='__main__':
    torch.cuda.init()

from portallayout.continuation import learning, inputs, verify
from portallayout.continuation.inputs import ROOT, old, groups, SEEDS, read, save, digest
from experiments.polylayout_continuation import train, model, geometry


def main():
    if not read(ROOT/'gate.json')['training_allowed']:
        raise ValueError('True extension or weak wall protection failed')
    g = groups()
    data,_ = train.load_set(old.ROOT,g['train'],old.INPUTS+old.LABELS,'cuda',False)
    del _
    val,rooms = train.load_set(old.ROOT,g['selection'],old.OBSERVATIONS+old.LABELS+('polygon',),'cuda',False)
    rooms = [{k:r[k] for k in old.OBSERVATIONS+('polygon',)} for r in rooms]
    files = [Path(__file__),ROOT/'gate.json',ROOT/'inputs.json'] + [
        Path(m.__file__) for m in (learning,inputs,verify,old,train,model,geometry)]
    cfg = dict(amp=True,epochs=60,batch_size=32,torch=str(torch.__version__),
               selection='source_selection_mean_iou',sources={p.name:digest(p) for p in files})
    for split,tensors in [('train',data),('selection',val)]:
        h=hashlib.sha256()
        for k,t in tensors.items():
            h.update(k.encode())
            h.update(t.cpu().numpy().tobytes())
        cfg[split]=h.hexdigest()
    if cfg['train']!=read(old.ROOT/'models/T2_123/contract.json')['train_tensors']:
        raise ValueError('Training tensors are not identical to original')
    print('GPU',torch.cuda.get_device_name(),'train',len(g['train']),'selection',len(rooms))
    records={}
    with ProcessPoolExecutor(max_workers=5,mp_context=mp.get_context('spawn')) as pool:
        for seed in SEEDS:
            for key in learning.ARMS:
                torch.manual_seed(seed)
                net=learning.ReliabilityModel(key).cuda()
                name=f'{key}_{seed}'
                batch=train.supervision(data,g['train'],1.,key=='shifted')
                config=dict(cfg,intervention=key,seed=seed)
                records[name]=train.train_one(net,'T2',seed,ROOT/'models'/name,config,batch,val,rooms,pool)
                save(ROOT/'training_status.json',records)
    save(ROOT/'freeze.json',records)


if __name__=='__main__':
    with (ROOT/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
