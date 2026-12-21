"""Source-only hyperparameter selection with an explicit, immutable grid."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from portallayout.continuation import inputs, round2_inputs as samples, round2_solver as solver
from portallayout.evaluation import benchmark_geometry as geo, benchmark_cases as bc


def contract(root):
    mods = (samples,solver,solver.wr,solver.module_study)
    return dict(sources={Path(m.__file__).name:inputs.digest(Path(m.__file__)) for m in mods},
                posteriors=inputs.digest(root/"selection/complete.json"),
                weights=[list(x) for x in solver.GRID],seeds=list(inputs.SEEDS),model="Z3",
                protocol="selection_mean_iou2d_2_4_equal_seeds")


def prepare_cached(uid,obs,records):
    rgb=[samples.features.decode(c) for c in records]
    return solver.wr.prepare(obs,rgb,records)


def _grid(job):
    root,group,rooms,limit,selection = job
    base = root/"search"/group
    if (base/"scores.json").exists():
        return inputs.read(base/"scores.json")
    names = ["Z3_"+str(s) for s in inputs.SEEDS[:1 if limit else None]]
    edges = {u:prepare_cached(u,obs,records) for u,(obs,records) in rooms.items()}
    totals = []
    for v in (2,4):
        batch = {u:dict(obs=samples.pack_observations(obs,v),mirror=False,floor=0.,
                       edges={k:value[:v] for k,value in edges[u].items()},
                       post=samples.read_selection(selection,u,v,names))
                 for u,(obs,records) in rooms.items()}
        preds = solver.predict_group(batch,names)
        # The prediction file is closed before opening ground truth.
        inputs.save(base/f"prediction_{v}.json",preds)
        gts = {u:geo._footprint(dict(xy=inputs.old.read_room(inputs.old.ROOT,u,("polygon",))["polygon"]))
               for u in batch}
        for key,rows in preds.items():
            name,idx = key.split("/")
            totals.extend([int(idx),v,name,uid,geo._planar(geo._footprint(row),gts[uid])["iou2d"]]
                          for uid,row in rows.items())
    inputs.save(base/"scores.json",totals)
    return totals


def choose(rows,n_expected):
    table=[]
    for i,params in enumerate(solver.GRID):
        vals = {v:[x for idx,k,name,uid,x in rows if i==idx and k==v and x is not None] for v in (2,4)}
        score = {str(v):float(np.mean(a)) if a else None for v,a in vals.items()}
        eligible = all(len(a)==n_expected for a in vals.values())
        table.append(dict(index=i,parameters=list(params),iou=score,valid=[len(a) for a in vals.values()],
                          mean=sum(score.values())/2 if eligible else None))
    winner = min((x for x in table if x["mean"] is not None),
                 key=lambda x:(-x["mean"],x["parameters"][1:],x["parameters"][0]))
    return dict(winner=winner,grid=table)


def run(root, workers=6, limit=None, selection=None):
    if selection is None:
        selection=root
    if limit and root==selection:
        raise ValueError("A smoke run needs a separate root")
    spec = dict(contract(selection),limit=limit,script=inputs.digest(Path(__file__)))
    stamp = root/"search/contract.json"
    if stamp.exists() and inputs.read(stamp)!=spec:
        raise ValueError("Selection source or population changed; use a fresh search root")
    inputs.save(stamp,spec)
    uids = inputs.groups()["selection"][:limit]
    index=inputs.read(selection/"selection/complete.json")["files"]
    for uid in uids:
        for v in (2,4):
            key=f"{v}/{uid}.npz"
            if inputs.digest(selection/"selection"/key)!=index[key]:
                raise ValueError("Selected posterior changed "+key)
    groups = defaultdict(dict)
    for uid,_,records in samples.features.rooms("selection",set(uids)):
        obs=inputs.old.read_room(inputs.old.ROOT,uid,inputs.old.OBSERVATIONS)
        groups[uid.rsplit("/",1)[0]][uid] = (obs,records)
    jobs = [(root,group,rooms,limit,selection) for group,rooms in groups.items()]
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,result in enumerate(pool.map(_grid,jobs),1):
            rows.extend(result)
            if i%5==0 or i==len(groups):
                print("Selection groups",i,len(groups),flush=True)
    data = choose(rows,len(uids)*(1 if limit else len(inputs.SEEDS)))
    data.update(contract=spec,rooms=len(uids))
    inputs.save(root/("smoke.json" if limit else "locked.json"),data)
    print("Selection result",data["winner"],flush=True)
