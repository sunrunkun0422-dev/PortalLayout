"""Frozen geometric ablations. All fitting and phase choices use observations only."""
import itertools
import time

import numpy as np

from portallayout.continuation import module_study
from portallayout.evaluation import benchmark_portal as portal
from portallayout.geometry import wall_refinement as wr

# A0 is the unchanged fit. C0 controls for the additional 5 iterations.
DESIGN = dict(C0=("point","off","off"), A1=("full","off","off"), A2=("point","real","off"),
              A3=("point","off","soft"), A4=("full","real","off"), A5=("full","off","soft"),
              A6=("point","real","soft"), A7=("full","real","soft"),
              single=("single","real","soft"), gaussian=("gaussian","real","soft"),
              roll=("roll","real","soft"), shift=("full","shift","soft"),
              hard=("full","real","hard"), height=("full","real","soft"),
              rectangle=("full","real","soft"), mixed=("full","real","soft"))
GRID = list(itertools.product((.1,.2,.3),(.01,.03,.1),(.01,.03,.1)))


def candidate(room, pred, topology):
    obs,depth = room["obs"],pred["depth"]
    begin = time.perf_counter()
    fits = module_study.five_fits(obs,depth)
    mask = np.zeros_like(depth,dtype=bool)
    choice,initial = module_study.select(fits,obs,depth,mask)
    failed = dict(status="no_valid_candidate",reason="No finite five-fit score")
    item = dict(obs=obs,edges=room["edges"],**pred)
    item.update(initial=initial or failed, choice=choice, one=fits[0],
                base_ms=(time.perf_counter()-begin)*1000.)
    if topology:
        rect = wr.rectangle(obs,depth)
        index,mix = module_study.select(fits[:4]+[rect],obs,depth,mask)
        item.update(rectangle=rect,mixed=mix or failed,mixed_index=index)
    return item


def fit_variant(items, variant, parameters):
    mode,edge,axis = DESIGN[variant]
    if variant in ("rectangle","mixed"):
        items = [dict(x,initial=x[variant]) for x in items]
    # A solitary room has no cross-room evidence. Do not add artificial curvature
    # by treating its own estimated direction as an independent observation.
    if sum(x["initial"].get("status")=="ok" for x in items)<2:
        axis = "off"
    return wr.refine_group(items,mode,edge,axis,*parameters,steps=5,optimize_height=variant=="height")


def predict_group(rooms, names, parameters=None, compact=False):
    """For each method, first choose the common GT-free phase, then refine exactly once."""
    keys = list(rooms)
    variants = ["C0","A4","A7"] if compact else list(DESIGN)
    result = {}
    for name in names:
        items = [candidate(rooms[k],rooms[k]["post"][name],parameters is not None and not compact) for k in keys]
        def store(arm,outputs,ms):
            rows = {}
            for k,item,fit in zip(keys,items,outputs):
                room = rooms[k]
                row = portal._prediction(fit,room["mirror"],room["floor"])
                row.update(choice=item["mixed_index"] if arm=="mixed" else
                           0 if arm in ("one","rectangle") else item["choice"],
                           base_ms=item["base_ms"],refine_ms=ms)
                rows[k]=row
            result[name+"/"+arm] = rows
        if parameters is None:
            # With one room, the soft-axis penalty is identically zero.
            cached = {}
            for i,p in enumerate(GRID):
                token = p if len(keys)>1 else p[:2]
                if token not in cached:
                    t = time.perf_counter()
                    fitted = fit_variant(items,"A7",p)
                    cached[token] = fitted,1000.*(time.perf_counter()-t)/len(keys)
                store(str(i),*cached[token])
        else:
            store("one",[x["one"] for x in items],0.)
            store("A0",[x["initial"] for x in items],0.)
            for arm in variants:
                t = time.perf_counter()
                fitted = fit_variant(items,arm,parameters)
                store(arm,fitted,1000.*(time.perf_counter()-t)/len(keys))
    return result
