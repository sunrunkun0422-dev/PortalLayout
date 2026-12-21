"""Apply locked parameters to prediction-only room streams; never open scoring labels."""
import multiprocessing
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from portallayout.continuation import inputs, round2_inputs as data, round2_solver as solver
from portallayout.evaluation import benchmark_cases as bc, round2_selection as select
from portallayout.models import wall_posterior

PAIRED = ("selection","calibration","test","stanford")


def locked(root):
    config = inputs.read(root/"tuning/locked.json")
    if config["contract"] != dict(select.contract(root),limit=None,script=inputs.digest(Path(select.__file__))):
        raise ValueError("Frozen source selection does not match current code")
    return tuple(config["winner"]["parameters"])


def _paired_task(job):
    dest,params,bundle,files,signature = job
    start = time.perf_counter()
    prepared = {}
    for uid,(obs,views) in bundle.items():
        edge = select.prepare_cached(uid,obs,views)
        prepared[uid]=edge
    for v,path,posts in files:
        batch={}
        for uid,(obs,views) in bundle.items():
            batch[uid] = dict(obs=data.pack_observations(obs,v),post=posts[uid],
                floor=data.ground_height(views[:v]),mirror="camera_rt_matrix" in views[0],
                edges={k:a[:v] for k,a in prepared[uid].items()})
        names=list(next(iter(posts.values())))
        output=solver.predict_group(batch,names,params)
        ids = {u:obs["view_ids"][:v].tolist() for u,(obs,_) in bundle.items()}
        save_result(path,output,ids,signature,time.perf_counter()-start)
    return str(dest)


def save_result(path,output,ids,signature,duration,**kw):
    inputs.save(path,dict(run=signature,ids=ids,seconds=duration,predictions=output,
                          checksum=bc.signature(output),**kw))


def _existing(path,sig):
    if not path.exists():
        return False
    r=inputs.read(path)
    if r["run"]!=sig or bc.signature(r["predictions"])!=r["checksum"]:
        raise ValueError("Output or contract mismatch "+str(path))
    return True


def collect_jobs(pool,stream,worker,count,progress):
    queue=deque()
    for args in stream:
        queue.append(pool.submit(worker,args))
        if len(queue)>=count:
            progress(queue.popleft().result())
    while queue:
        progress(queue.popleft().result())


def paired(args,split,models,params,signature,out,progress):
    root=args.root
    obs=data.observations(split)
    groups=data.grouped(list(obs)[:args.limit],split)
    counts = (2,) if split=="stanford" else (2,4)
    paths = {g:{v:out/f"{split}_{v}"/(g+".json") for v in counts} for g in groups}
    remaining = {g:[v for v,p in f.items() if not _existing(p,signature)] for g,f in paths.items()}
    wanted = {u for g,rooms in groups.items() if remaining[g] for u in rooms}
    if not wanted:
        return
    camera = {u:records for u,_,records in data.features.rooms(split,wanted)}
    if set(camera)!=wanted:
        raise ValueError("Camera iterator mismatch")
    start=time.perf_counter()
    predictions = {}
    if split!="selection":
        if args.device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        for uid,v,post in data.paired_predictions(args.source,root,models,split,args.device,args.limit):
            if uid in wanted:
                predictions[uid,v]=post
        inputs.save(out/(split+"_inference.json"),dict(rooms=len(wanted),seconds=time.perf_counter()-start,
            peak_mib=torch.cuda.max_memory_allocated()/2**20 if args.device=="cuda" else None))
    def stream():
        for g,rooms in groups.items():
            files=[]
            for v in remaining[g]:
                post={u:(data.read_selection(root,u,v,models) if split=="selection" else
                         predictions.pop((u,v))) for u in rooms}
                files.append((v,paths[g][v],post))
            if files:
                yield g,params,{u:(obs[u],camera[u]) for u in rooms},files,signature
    # Keep CUDA in the parent. Bound the number of queued full posterior tensors.
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        collect_jobs(pool,stream(),_paired_task,max(args.workers,3),progress)


def _floor_task(task):
    key,path,sig,params,rooms,singles,ids,names,prepare_s,peak = task
    begin=time.perf_counter()
    out = solver.predict_group(rooms,names,params,compact=True) if rooms else {
        n+"/"+a:{} for n in names for a in ("one","A0","C0","A4","A7")}
    for row in out.values():
        row.update(singles)
    save_result(path,out,ids,sig,time.perf_counter()-begin,prepare_s=prepare_s,peak_mib=peak)
    return key


def floors(args,split,models,params,signature,out,progress):
    from portallayout.continuation import round2_full as full
    dataset = "stanford" if split=="expanded" else "zind"
    keys = [k for k in full.benchmark_keys() if k.startswith(dataset+"/")][:args.limit]
    def stream():
        for key in keys:
            path=out/"benchmark"/(key+".json")
            if _existing(path,signature):
                continue
            case=full.load_case(key)
            ids={u:[v["uid" if dataset=="stanford" else "observation_id"] for v in views]
                 for u,views in case["rooms"].items()}
            start=time.perf_counter()
            if args.device=="cuda":
                torch.cuda.reset_peak_memory_stats()
            rooms,singles=full.prepare_case(case,args.root,models,args.device)
            if set(rooms)|set(singles)!={u for u,views in ids.items() if views}:
                raise ValueError("Dropped observations "+key)
            peak=torch.cuda.max_memory_allocated()/2**20 if args.device=="cuda" else None
            yield key,path,signature,params,rooms,singles,ids,list(models),time.perf_counter()-start,peak
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        collect_jobs(pool,stream(),_floor_task,3,progress)


def run(args):
    root=args.root
    out=root/"predictions"
    if args.limit:
        out=root/"smoke"/args.label
    params = locked(root) if not args.limit else (.2,.03,.03)
    names = [f"{a}_{s}" for s in args.seeds for a in ("Z3","Z5")]
    stamp = dict(params=list(params),device=args.device,seeds=args.seeds,limit=args.limit,
                 code={p.name:inputs.digest(p) for p in
                     [Path(m.__file__) for m in (solver,solver.wr,wall_posterior,data,select)]+[Path(__file__)]},
                 checkpoints={n:inputs.digest(args.source/"visual"/n/"best.pt") for n in names},
                 manifest=inputs.digest(args.source/"rooms.json"),
                 freeze=None if args.limit else inputs.digest(root/"tuning/locked.json"))
    path=out/"contract.json"
    if path.exists() and inputs.read(path)!=stamp:
        raise ValueError("Choose a new output directory for a changed run")
    inputs.save(path,stamp)
    signature=bc.signature(stamp)
    models=wall_posterior.load_models(args.source,("Z3","Z5"),args.device,args.seeds)
    for split in args.splits:
        folder = out/(split+"_status.json")
        start=time.perf_counter()
        completed=[]
        sig=signature
        if split not in PAIRED:
            from portallayout.continuation import round2_full
            spec=dict(pipeline=signature,source=inputs.digest(Path(round2_full.__file__)),
                      benchmark=inputs.digest(bc.DEFAULT_ROOT/"manifest.json"))
            contract=out/"benchmark_contract.json"
            if contract.exists() and inputs.read(contract)!=spec:
                raise ValueError("Changed benchmark adapter")
            inputs.save(contract,spec)
            sig=bc.signature(spec)
        def progress(group):
            completed.append(group)
            state=dict(stage="predicting",split=split,completed=len(completed),
                       last=group,elapsed_s=time.perf_counter()-start)
            inputs.save(folder,state)
            if len(completed)%5==0 or len(completed)==1:
                print(state,flush=True)
        print("Starting",split,params,flush=True)
        try:
            inputs.save(folder,dict(stage="loading",split=split))
            function = paired if split in PAIRED else floors
            function(args,split,models,params,sig,out,progress)
            inputs.save(folder,dict(stage="finished",split=split,new_groups=len(completed),
                                    elapsed_s=time.perf_counter()-start))
        except Exception as exc:
            inputs.save(folder,dict(stage="failed",split=split,error=str(exc)))
            raise
        print("Completed",split,flush=True)
