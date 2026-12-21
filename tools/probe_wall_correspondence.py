"""Measure directional information in frozen correlations on selection houses only."""
import argparse
import csv
from pathlib import Path

import numpy as np

from portallayout.continuation import inputs, wall_features, wall_sweep
from portallayout.evaluation.benchmark_statistics import _weights


def retrieve(volume, views):
    # Anchor and first V-1 neighbours all belong to the requested nested view set.
    scores = volume[:views, :, :, :views-1].astype(np.int32)
    full = scores.sum(axis=(3,4))
    centre = scores[...,2].sum(axis=3)
    aligned = wall_features.GRID[full.argmax(-1)]
    # A permutation preserves the distributions of winning depths and costs exactly.
    return dict(wide=aligned, rotated=np.roll(aligned,64,axis=1),
                horizon=wall_features.GRID[centre.argmax(-1)])


def aggregate(rows, views, group):
    selected = [r for r in rows if r["views"]==views and r["group"]==group]
    names = ("n","wide","rotated","horizon")
    houses = sorted({r["uid"].split("/")[0] for r in selected})
    counts = np.zeros((len(houses),len(names)),dtype=np.int64)
    for r in selected:
        counts[houses.index(r["uid"].split("/")[0])] += [r[k] for k in names]
    total = counts.sum(0)
    draws = _weights(len(houses)) @ counts
    draws = draws[draws[:,0]>0]
    out = dict(views=views,group=group,rooms=len(selected),houses=len(houses),
               **dict(zip(names,total.tolist())))
    for j,name in enumerate(names[2:],2):
        ds = (draws[:,1]-draws[:,j])/draws[:,0]
        lo,hi = np.percentile(ds,[2.5,97.5])
        out[name+"_delta"] = (total[1]-total[j])/total[0]
        out[name+"_low"], out[name+"_high"] = lo, hi
    return out


def run(cache,out):
    rows = []
    for uid in inputs.groups()["selection"]:
        with np.load(cache/"wide"/(uid+".npz"),allow_pickle=False) as z:
            volume = z["corr"]
            pred = {v:retrieve(volume,v) for v in (2,4)}
            ids = z["view_ids"]
        data = inputs.old.read_room(inputs.old.ROOT,uid,("valid","gt","near","far","view_ids"))
        assert np.array_equal(ids,data["view_ids"])
        for views, depth in pred.items():
            rows.extend(wall_sweep.score(uid,depth,data))
    summary = [aggregate(rows,v,group) for v in (2,4)
               for group in ("valid","both_wrong","both_wrong_small_gap")]
    out.mkdir(parents=True,exist_ok=True)
    for name,table in (("rays",rows),("summary",summary)):
        with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    inputs.save(out/"source.json", dict(contract=inputs.digest(cache/"wide/contract_selection.json"),
                index=inputs.digest(cache/"wide/index_selection.json"),
                source=inputs.digest(Path(__file__)),grid=wall_features.GRID.tolist(),shift=64))
    for row in summary:
        print(row)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.cache,args.out)
