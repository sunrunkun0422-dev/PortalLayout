"""Produce frozen predictions and visual observations, without opening any labels."""
import csv
import fcntl
import gzip
import hashlib
import json
import pickle
import shutil
import time
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from portallayout.continuation import inputs, round2_full as full, round2_solver as solver
from portallayout.evaluation import benchmark_cases as bc, benchmark_portal as bp
from portallayout.geometry import wall_refinement as wr
from portallayout.models import wall_posterior as wp

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "experiments/layout_transfer/round1_20261220"
ROUND2 = SOURCE.parent / "round2_20261221"
DEFAULT = PROJECT / "experiments/floor_relations/20261221"
SEEDS = (123, 3407, 2026)
ZIND = bp.ZIND


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def frozen(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if inputs.read(path) != json.loads(json.dumps(record)):
            raise ValueError("Changed contract, choose a fresh output directory: " + str(path))
    else:
        inputs.save(path, record)
    return signature(record)


def pack(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wb", compresslevel=2) as stream:
        pickle.dump(obj, stream, protocol=4)
    tmp.replace(path)


def unpack(path):
    # Internal artifacts from a locally pinned run only.
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def lock(root, name):
    root.mkdir(parents=True, exist_ok=True)
    stream = (root/(name+".lock")).open("a")
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return stream


def rows(name):
    with (ZIND/"index"/(name+".csv")).open(encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


@lru_cache(None)
def inventory():
    groups = inputs.read(SOURCE/"rooms.json")
    homes = {k: {u.split("/")[0] for u in groups[k]} for k in ("train","selection","calibration")}
    spec = {}
    for r in rows("floors"):
        if r["metric"]!="1" or int(r["rooms"])<2:
            continue
        h, split = r["house"], r["split"]
        if split=="val":
            role = next((k for k in ("selection","calibration") if h in homes[k]),None)
            if role is None:
                continue
        elif split=="train":
            role = "train" if h in homes["train"] else "fresh"
        else:
            role = "test"
        g = h+"/"+r["floor"]
        spec[g] = dict(group=g, split=split, role=role, uid=r["floor_uid"], rooms={},
                       posed=int(r["posed"]), multi=int(r["multi"]))
    for r in rows("rooms"):
        g = r["house"]+"/"+r["floor"]
        if g in spec:
            spec[g]["rooms"][r["room"]] = int(r["centers"])
    sets = {role:{k.split("/")[0] for k,v in spec.items() if v["role"]==role}
            for role in ("train","fresh","selection","calibration","test")}
    if sum(map(len,sets.values())) != len(set.union(*sets.values())):
        raise ValueError("house overlap")
    return spec


def fold_map():
    ids = sorted({g.split("/")[0] for g,r in inventory().items() if r["role"]=="train"},
                 key=lambda h: signature(["z3-folds",h]))
    return {h:i%5 for i,h in enumerate(ids)}


@lru_cache(None)
def observation_index():
    return {r["observation_id"]:(r["sha256"],r["pano"]) for r in rows("observations") if r["posed"]=="1"}


def cases(role, limit=None):
    if role in ("test","strict","stanford","stanford_two"):
        for key in inputs.read(bc.DEFAULT_ROOT/"manifest.json")["cases"]:
            stan = key.startswith("stanford/")
            if stan != role.startswith("stanford"):
                continue
            if not stan and role=="strict" and key.split("/",1)[1].rsplit("/",1)[0] not in inputs.read(bc.DEFAULT_ROOT/"manifest.json")["strict"]:
                continue
            if key.endswith("/all") != (role in ("test","stanford")):
                continue
            yield full.load_case(key)
            if limit is not None:
                limit -= 1
                if limit == 0:
                    return
        return
    groups = [g for g,r in inventory().items() if r["role"]==role]
    for group in sorted(groups, key=lambda g:signature(["floor",g]))[:limit]:
        r = inventory()[group]
        raw = inputs.read(ZIND/"known_pose/all"/r["split"]/(group+".json"))
        rooms = {key:[] for key in sorted(r["rooms"])}
        if r["uid"]!=raw["floor_uid"] or r["posed"]!=len(raw["observations"]):
            raise ValueError(group)
        for view in raw["observations"]:
            digest,pano = observation_index()[view["observation_id"]]
            rooms[view["room"]].append(dict(view,pano=pano,sha256=digest))
        for vs in rooms.values():
            vs.sort(key=lambda v:(int(v["pano"].split("_")[-1]),v["observation_id"]))
        yield bc.make_case("zind",group,rooms,0)


def path_for(root,role,case):
    return root/"observations"/role/(bc.case_key(case)+".pkl.gz")


@torch.inference_mode()
def images(obs, rgb, records, models, device, multi):
    backbone = full.wf.frontend._models(str(device))[0].eval()
    # Keep one pyramid per view, reuse visual columns across all seeds.
    pyramids = []
    for start in range(0,len(rgb),4):
        batch = torch.from_numpy(np.stack(rgb[start:start+4])).to(device)
        level = backbone(batch.permute(0,3,1,2).float().contiguous()/255.,
                         return_feature_pyramid=True)["feature_2d_pyramid"][1]
        pyramids.extend(level.cpu().unbind())
    columns = full.wf.encode(torch.stack(pyramids),256,0)[0].numpy()
    if not multi:
        return columns, {}
    result = {}
    rotation = None
    if "camera_rt_matrix" in records[0]:
        z = [v["center_xyz_m"][2] for v in records]
        rotation = np.asarray([v["camera_rt_matrix"] for v in records])[:,:3,:3]
    else:
        z = [v["camera_height_m"] for v in records]
    centers = np.column_stack((obs["centers"],z))
    for ids, anchors in full._windows(obs["centers"]).items():
        idx = list(ids)
        sample = {k:a[idx] for k,a in obs.items()}
        pyramid = torch.stack([pyramids[i] for i in ids]).to(device)
        rot = None if rotation is None else torch.as_tensor(rotation[idx],device=device,dtype=torch.float32)
        visual,corr = full.wf.correlate(pyramid, torch.as_tensor(centers[idx],device=device,dtype=torch.float32),
            torch.as_tensor(sample["rays"],device=device,dtype=torch.float32),"wide",rot,64)
        sample.update(visual=visual.cpu().numpy(),corr=corr.cpu().numpy())
        out = wp.predict_batch(models,[sample],len(ids),device)[0]
        for name, fields in out.items():
            if name not in result:
                result[name] = {k:np.empty((len(rgb),*arr.shape[1:]),dtype=arr.dtype) for k,arr in fields.items()}
            for k,arr in fields.items():
                result[name][k][anchors] = arr[[ids.index(a) for a in anchors]]
    return columns,result


def extract(case, models, device):
    mirror = case["dataset"]=="stanford"
    height = bp._contract(device)[0]["height_m"]
    # The legacy frontend writes disposable per-image shards. Only keep the compact floor.
    with TemporaryDirectory(prefix="floor-obs-") as tmp:
        samples = bp._observations(case,Path(tmp),device)
    views, singles, rooms, entropy = {},{},{},{}
    for key,obs in samples.items():
        records = case["rooms"][key]
        multi = len(bc.draw_two({key:records},1)[key])==2 if not mirror else len(records)>1
        z = bp._floor(records,mirror,height)
        rgb = [full.wf.decode(v) for v in records]
        visual,post = images(obs,rgb,records,models,device,multi)
        flip = bp.stanford.MIRROR if mirror else np.ones(2)
        views[key] = [dict(center=obs["centers"][i]*flip,rays=(obs["rays"][i]*flip).astype("f4"),
                    near=obs["near"][i].astype("f4"),far=obs["far"][i].astype("f4"),
                    prob=obs["prob"][i].astype("f4"),visual=visual[i],
                    observation_id=v["uid" if mirror else "observation_id"])
                      for i,v in enumerate(records)]
        if multi:
            rooms[key] = dict(obs=obs,post=post,edges=wr.prepare(obs,rgb,records),floor=z,mirror=mirror)
            entropy[key] = {name:(-(f["mass"]*np.log(f["mass"].clip(1e-12))).sum(-1)).astype("f2")
                            for name,f in post.items()}
        else:
            singles[key] = dict(bp._single(obs,mirror,z),single=True)
    arms = {}
    for name in models:
        items = [solver.candidate(room,room["post"][name],False) for room in rooms.values()]
        for arm in ("hard","A4","A7"):
            fitted = solver.fit_variant(items,arm,(.2,.1,.03)) if items else []
            arms[name+"/"+arm] = dict(singles)
            for (k,r),p in zip(rooms.items(), fitted):
                arms[name+"/"+arm][k] = dict(bp._prediction(p,mirror,r["floor"]),single=False)
    return dict(case=case,views=views,predictions=arms,entropy=entropy)


def source_contract():
    paths = [Path(__file__),Path(full.__file__),Path(wr.__file__),Path(solver.__file__),
             Path(bp.__file__),Path(wp.__file__),Path(full.wf.__file__),SOURCE/"rooms.json",
             bc.DEFAULT_ROOT/"manifest.json",ZIND/"index/observations.csv",ZIND/"index/rooms.csv",
             ZIND/"index/floors.csv",bp.frontend.CHECKPOINT]
    return {str(p.relative_to(PROJECT)):inputs.digest(p) for p in paths}


def prepare(root,role,seeds,device,limit=None,folds=None):
    with lock(root,"prepare-"+role):
        models = wp.load_models(SOURCE,("Z3",),device,seeds)
        checksums = {n:inputs.digest(SOURCE/"visual"/n/"best.pt") for n in models}
        fmap = fold_map()
        if folds:
            from portallayout.engine.relation_folds import load_fold
            checksums.update({str(p):inputs.digest(p) for p in sorted(folds.glob("*/best.pt"))})
        contract = dict(code=source_contract(),weights=checksums,folds=bool(folds),device=device,
                        role=role,seeds=list(seeds),torch=str(torch.__version__))
        sig = frozen(root/"observations"/role/"contract.json",contract)
        start = time.monotonic()
        stats = dict(role=role,complete=False,count=0,new=0,views=0,size=0,seconds=0)
        for case in cases(role,limit):
            path = path_for(root,role,case)
            if path.is_file():
                stored = unpack(path)
                if stored["sig"]!=sig or stored["case"]!=case:
                    raise ValueError(str(path))
                del stored
            else:
                if shutil.disk_usage(root).free < 512*1024**2:
                    raise RuntimeError("Less than 512 MiB available. Resume with the same contract after adding storage.")
                modelset = models
                if folds and role=="train":
                    modelset = load_fold(folds,fmap[case["group"].split("/")[0]],seeds,device)
                packet = extract(case,modelset,device)
                pack(path,dict(packet,sig=sig))
                stats["new"]+=1
            stats.update(count=stats["count"]+1,size=stats["size"]+path.stat().st_size,
                         views=stats["views"]+sum(map(len,case["rooms"].values())),
                         seconds=round(time.monotonic()-start,2),last=bc.case_key(case))
            inputs.save(root/("status_"+role+".json"),stats)
            if stats["count"]%10==0 or stats["count"]==1:
                print(stats,flush=True)
        stats["complete"]=True
        if device=="cuda":
            stats["peak_mib"]=torch.cuda.max_memory_allocated()/2**20
        inputs.save(root/("status_"+role+".json"),stats)
        print(stats,flush=True)
