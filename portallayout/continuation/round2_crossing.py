"""Round two matched-prior training and post-freeze room evaluation."""
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from portallayout.continuation import inputs, layout_runner as runner
from portallayout.evaluation import wall_inference as inference
from portallayout.models import equal_prior, layout_termination


TRIALS = tuple((arm, tag) for tag in equal_prior.LABEL_MODES for arm in ("Z5", "Z6"))
MICRO = 2


def training_data(source, device, limit):
    cache = source/"cache"
    _, train = runner.dataset("train", "Z5", cache, device, limit)
    rooms, val = runner.dataset("selection", "Z5", cache, device, limit)
    data = dict(train=runner.fingerprint(train), val=runner.fingerprint(val),
                n_train=len(train["near"]), n_val=len(rooms))
    if limit is None:
        previous = inputs.read(source/"visual/Z5_123/contract.json")
        if any(previous[key] != value for key, value in data.items()):
            raise ValueError("Tensor sources differ from frozen round one")
    return (train, rooms, val), data


def contract(source, device, limit, epochs, data):
    paths = [Path(m.__file__) for m in (runner.layout_rays, equal_prior, layout_termination)]
    paths += [Path(__file__), inputs.dataset.PROJECT/"tools/run_round2_crossing.py"]
    sources = inference._sources()
    sources.update({str(p.relative_to(inputs.dataset.PROJECT)):inputs.digest(p) for p in paths})
    return dict(epochs=epochs, device=device, hardware=torch.cuda.get_device_name() if device=="cuda" else "cpu",
                micro=MICRO, batch_size=32, limit=limit, torch=str(torch.__version__),
                sources=sources, selection="two_four_mean_single_fit", **data,
                manifest=inputs.digest(inputs.old.ROOT/"manifest.json"),
                source=inputs.digest(source/"run.json"), sampling=inputs.digest(source/"sampling.npz"),
                wide={f.name:inputs.digest(f) for f in sorted((source/"cache/wide").glob("contract_*.json"))
                      if f.stem != "contract_test"})


def fit(root, data, spec, pool):
    train, rooms, val = data
    arm, tag, seed, epochs = (spec[k] for k in ("arm","labels","seed","epochs"))
    device = spec["device"]
    name = f"{arm}_{tag}_{seed}"
    folder = root/"models"/name
    folder.mkdir(parents=True, exist_ok=True)
    previous, last, best_path = folder/"contract.json", folder/"last.pt", folder/"best.pt"
    if previous.exists() and inputs.read(previous)!=spec:
        raise ValueError(f"Changed experiment contract for {name}")
    if (folder/"complete.json").exists():
        done = inputs.read(folder/"complete.json")
        if done["sha256"]!=inputs.digest(best_path):
            raise ValueError(f"Changed checkpoint for {name}")
        return done
    inputs.save(previous,spec)
    torch.manual_seed(seed)
    model = equal_prior.EqualPriorTermination(arm, tag).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=device=="cuda")
    best, best_epoch, history = -math.inf, 0, []
    if last.exists():
        checkpoint = torch.load(last,map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["opt"])
        scaler.load_state_dict(checkpoint["scaler"])
        best,best_epoch,history = (checkpoint[k] for k in ("best","best_epoch","history"))
        torch.set_rng_state(checkpoint["cpu_rng"])
        if device=="cuda":
            torch.cuda.set_rng_state(checkpoint["gpu_rng"])
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(history)+1,epochs+1):
        started = monotonic()
        scale = epoch/3 if epoch<=3 else .5*(1+math.cos(math.pi*(epoch-3)/(epochs-2)))
        opt.param_groups[0]["lr"] = lr = 3e-4*scale
        losses = runner.train_epoch(model,opt,scaler,train,arm,seed,epoch,MICRO,device)
        middle = monotonic()
        metrics = runner.validation(model,rooms,val,pool,MICRO*2)
        if metrics["eligible"] and metrics["score"]>best:
            best, best_epoch = metrics["score"], epoch
            runner._checkpoint(best_path,dict(model=model.state_dict(),epoch=epoch,score=best))
        row = dict(epoch=epoch,lr=lr,losses=losses,val=metrics,best=best if best_epoch else None,
                   best_epoch=best_epoch,train_s=middle-started,val_s=monotonic()-middle,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None,
                   scale=scaler.get_scale())
        history.append(row)
        runner._checkpoint(last, dict(model=model.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),
                                      best=best,best_epoch=best_epoch,history=history,cpu_rng=torch.get_rng_state(),
                                      gpu_rng=torch.cuda.get_rng_state() if device=="cuda" else None))
        inputs.save(folder/"history.json",history)
        inputs.save(root/"status.json",dict(stage="training",trial=name,**row))
        print(name,row,flush=True)
    if not best_epoch:
        raise RuntimeError(f"No model with complete validation coverage in {name}")
    done = dict(name=name,arm=arm,labels=tag,seed=seed,epochs=epochs,best_epoch=best_epoch,best=best,
                parameters=sum(p.numel() for p in model.parameters()),sha256=inputs.digest(best_path))
    inputs.save(folder/"complete.json",done)
    return done


def _strata(folder,key,views,ids):
    """Use only persisted predictions for post-hoc positive, negative and unknown scores."""
    rows = {}
    with np.load(folder/"depths"/(key+".npz"),allow_pickle=False) as depths:
        for uid in ids:
            room = inputs.old.read_room(inputs.old.ROOT,uid,("near","far","gt","valid","continuation"))
            obs = {k:v[:views] for k,v in room.items()}
            tag,gt,valid = (obs[k] for k in ("continuation","gt","valid"))
            depth = depths[uid]
            rows[uid] = {label:inference.scoring._ray_metrics(obs,depth,gt,valid&mask)
                         for label,mask in (("positive",tag==1),("negative",tag==0),
                                            ("unknown",(tag!=0)&(tag!=1)))}
    inputs.save(folder/"strata"/(key+".json"),rows)


def _score_test(folder,key,views,ids,paths,pool):
    """Use round one's per-room ZInD evaluator on the locked 362-room manifest."""
    path,meta,record = paths
    if list(ids) != inputs.groups()["test"]:
        raise ValueError("The four-camera test evaluation requires the full ordered manifest")
    evidence = inference._score_inputs("test", ids)
    output = folder/(key+".json")
    if "score_sha256" in record:
        if record["score_inputs"]!=evidence or record["score_sha256"]!=inputs.digest(output):
            raise ValueError(f"Changed test inputs or results for {key}")
        return
    with np.load(path,allow_pickle=False) as saved:
        jobs = (("test",views,u,saved[u]) for u in ids)
        rows = dict(pool.map(inference.scoring._score,jobs,chunksize=2))
    inputs.save(output,rows)
    record.update(score_inputs=evidence,score_sha256=inputs.digest(output))
    inputs.save(meta,record)
    print("Scored",output,len(rows),"failed",sum(r["failed"] for r in rows.values()),flush=True)


def evaluate(root, source, done, spec, pool, test_cache=None):
    """Persist all splits before opening their labels. Previews stay on selection."""
    name = done["name"]
    folder, scores = root/"models"/name, root/"scores"/name
    device,limit = spec["device"],spec["limit"]
    inputs.save(root/"status.json",dict(stage="scoring",trial=name))
    model = equal_prior.EqualPriorTermination(done["arm"],done["labels"])
    model.load_state_dict(torch.load(folder/"best.pt",map_location="cpu")["model"])
    model.to(device)
    jobs = []
    splits = ["selection"] if limit is not None else ["selection","calibration","stanford"]
    if limit is None and test_cache is not None:
        splits.append("test")
    for split in splits:
        cache = test_cache if split=="test" else source/"cache"
        ids,data = inference._observations(split,done["arm"],cache,device,limit)
        fingerprint = runner.fingerprint(data)
        if split=="selection" and fingerprint!=spec["val"]:
            raise ValueError(f"Selection samples changed for {name}")
        for views in ((2,) if split=="stanford" else (2,4)):
            key = f"{split}_{views}"
            pred = dict(checkpoint=done,training_contract=inputs.digest(folder/"contract.json"),
                        observations=fingerprint,split=split,views=views,
                        ids={u:values[:views] for u,values in ids.items()})
            paths = inference._persist(scores,key,pred,lambda:runner.predict(model,data,views,MICRO*2))
            jobs.append((key,split,views,ids,paths))
        del data
    del model
    for key,split,views,ids,paths in jobs:
        if split=="test":
            _score_test(scores,key,views,ids,paths,pool)
        else:
            inference._score(scores,key,split,views,ids,paths,pool)
        if split!="stanford":
            _strata(scores,key,views,ids)
    inputs.save(scores/"evaluated.json",dict(trial=name,sha256=done["sha256"],
                                            splits=[k for k,*_ in jobs]))
