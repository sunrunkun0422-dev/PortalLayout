"""Prediction-only room streams for the frozen 2/4-view and full-floor studies."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from portallayout.continuation import inputs, layout_runner, wall_features as features
from portallayout.evaluation import benchmark_cases as bc, benchmark_portal as portal
from portallayout.models.wall_posterior import predict_batch


def observations(split):
    if split == "stanford":
        return layout_runner.stanford_observations()
    return {u: inputs.old.read_room(inputs.old.ROOT,u,(*inputs.old.OBSERVATIONS,"view_ids"))
            for u in inputs.groups()[split]}


def paired_features(source,root,split,obs):
    cache = (root if split=="test" else source)/"cache/wide"
    index = inputs.read(cache/f"index_{split}.json")
    for uid,room in obs.items():
        f = cache/(uid+".npz")
        if inputs.digest(f) != index[uid]:
            raise ValueError("Changed frozen feature "+uid)
        with np.load(f,allow_pickle=False) as z:
            if not np.array_equal(z["view_ids"],room["view_ids"]):
                raise ValueError("Feature camera order changed "+uid)
            yield dict(room,visual=z["visual"],corr=z["corr"])


def paired_predictions(source,root,models,split,device,limit=None):
    """Run all nested counts from identical cached observations. No polygons or labels."""
    rooms = observations(split)
    ids = list(rooms)[:limit]
    samples = paired_features(source,root,split,rooms)
    for pos in range(0,len(ids),4):
        group = ids[pos:pos+4]
        batch = [next(samples) for _ in group]
        for v in ((2,) if split=="stanford" else (2,4)):
            for uid, pred in zip(group,predict_batch(models,batch,v,device)):
                yield uid,v,pred


def grouped(rooms,split):
    by_group = defaultdict(list)
    for uid in rooms:
        group = uid.split(":")[0] if split=="stanford" else uid.rsplit("/",1)[0]
        by_group[group].append(uid)
    return dict(by_group)


def pack_observations(obs,v):
    return {k:obs[k][:v] for k in inputs.old.OBSERVATIONS}


def ground_height(cameras):
    return portal._floor(cameras,"camera_rt_matrix" in cameras[0],inputs.read(portal.stanford.PRIOR)["height_m"])


def save_selection(root, source, models, device):
    """Keep only reusable selection posteriors on disk; stream all later splits."""
    base = root/"selection"
    previous = {f"{name}_{v}":np.load(source/"scores"/name/"depths"/f"selection_{v}.npz")
                for name in models for v in (2,4)}
    start = time.monotonic()
    spec = dict(models={n:inputs.digest(source/"visual"/n/"best.pt") for n in models},
        source={Path(f).name:inputs.digest(Path(f)) for f in
                (__file__,Path(__file__).parents[1]/"models/wall_posterior.py")},
        manifest=inputs.digest(source/"cache/wide/index_selection.json"),device=device)
    if (base/"contract.json").exists() and inputs.read(base/"contract.json")!=spec:
        raise ValueError("Use another root for a different selection contract")
    inputs.save(base/"contract.json",spec)
    hashes, max_error = {}, 0.
    for uid,v,preds in paired_predictions(source,root,models,"selection",device):
        dest = base/str(v)/(uid+".npz")
        dest.parent.mkdir(parents=True,exist_ok=True)
        data = {}
        for name,row in preds.items():
            orig = previous[f"{name}_{v}"][uid]
            err = float(np.abs(row["depth"]-orig).max())
            max_error = max(err,max_error)
            if not np.allclose(orig,row["depth"],rtol=1e-5,atol=1e-5):
                raise ValueError(f"Round-one prediction differs {uid} {name} {err}")
            data.update({name+"_"+k:val for k,val in row.items()})
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp,**data)
        tmp.replace(dest)
        hashes[str(dest.relative_to(base))] = inputs.digest(dest)
        if len(hashes)%20==0:
            print("Replayed selection room counts",len(hashes),"max_error",max_error,flush=True)
    for f in previous.values():
        f.close()
    status = dict(files=hashes,max_depth_error_m=max_error,elapsed_s=time.monotonic()-start)
    inputs.save(base/"complete.json",status)
    print("Complete",len(hashes),max_error,status["elapsed_s"])


def read_selection(root,uid,v,names):
    path = root/"selection"/str(v)/(uid+".npz")
    with np.load(path,allow_pickle=False) as z:
        return {name:{k:z[name+"_"+k] for k in ("mass","support","depth")} for name in names}
