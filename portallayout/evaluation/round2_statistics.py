"""One vote per room or floor, with paired draws and household-level uncertainty."""
from collections import defaultdict

import numpy as np

from portallayout.evaluation.benchmark_statistics import TIE, _weights, mean
from portallayout.continuation.inputs import SEEDS

METRICS = ("iou2d","iou3d","wall_offset_m","corner_error_m","axis_error_deg",
           "wall_count_error","height_error_m","missing_ratio","excess_ratio",
           "missing_m2","excess_m2","overlap_m2","room_iou","predicted","base_ms","refine_ms")
# Rows in binary order: distribution, appearance and shared axes are bits 0, 1, 2.
FACTORIAL = ("C0","A1","A2","A4","A3","A5","A6","A7")


def key(row):
    return row["model"]+"/"+row["arm"]


def collapse(rows, scope):
    """Require every seed and every expected draw; never count seeds as rooms."""
    by_method = defaultdict(dict)
    meta = {}
    strict = rows[0]["split"] == "strict"
    for r in rows:
        u = r["uid"]
        meta[u] = r
        inner = by_method[key(r)].setdefault(u,{})
        token = (str(r["draw"]),int(r["seed"]))
        if token in inner:
            raise ValueError("Repeated unit "+str((key(r),u,token)))
        inner[token] = r
    valid = {}
    by_seed = []
    for name,units in sorted(by_method.items()):
        seeds = (0,) if name.startswith("Poly/") else SEEDS
        stats = valid[name] = {}
        for u,draws in units.items():
            if {s for _,s in draws} - set(seeds):
                raise ValueError("Unexpected model seed")
            n_draws = 5 if strict else 1
            if len(draws)!=n_draws*len(seeds) or len(set(d for d,s in draws))!=n_draws:
                continue
            stats[u] = {m:mean((r.get(m) for r in draws.values()),complete=True) for m in METRICS}
        for seed in seeds:
            pairs = [[r.get("iou2d") for (_,s),r in d.items() if s==seed] for d in units.values()]
            scores = [mean(p,complete=True) for p in pairs if len(p)==(5 if strict else 1)]
            by_seed.append(dict(scope=scope,method=name,seed=seed,n=len(meta),
                                valid=sum(x is not None for x in scores),iou2d=mean(scores)))
    return valid,meta,by_seed


def uncertainty(groups,stanford):
    vals = dict(low=None,high=None,low_975=None,high_975=None,
                omit_min=None,omit_max=None,omit5=None)
    if len(groups)<2:
        return vals
    stats = np.array([[sum(v),len(v)] for _,v in sorted(groups.items())])
    if stanford:
        skipped = stats.sum(0)-stats
        effects = skipped[:,0]/skipped[:,1]
        vals.update(omit_min=float(min(effects)),omit_max=float(max(effects)),
                    omit5=mean(v for g,xs in groups.items() if g not in ("area_5a","area_5b") for v in xs))
    else:
        sample = _weights(len(groups)) @ stats
        l,a,b,h = map(float,np.percentile(sample[:,0]/sample[:,1],(1.25,2.5,97.5,98.75)))
        vals.update(low=a,high=b,low_975=l,high_975=h)
    return vals


def contrast(values,meta,ids,coeff,metric,stanford):
    """Sum of positive and negative parts. Interactions are differences of differences."""
    left,right,deltas = [],[],[]
    groups = defaultdict(list)
    for u in ids:
        sample = [values[k].get(u,{}).get(metric) for k in coeff]
        if None in sample:
            continue
        a = sum(w*x for w,x in zip(coeff.values(),sample) if w>0)
        b = sum(-w*x for w,x in zip(coeff.values(),sample) if w<0)
        left.append(a)
        right.append(b)
        deltas.append(a-b)
        groups[meta[u]["group"].split("/")[0]].append(a-b)
    sign = 1 if metric in ("iou2d","iou3d","room_iou","predicted") else -1
    return dict(n=len(ids),valid=len(deltas),groups=len(groups),left=mean(left),right=mean(right),
                delta=mean(deltas),wins=sum(sign*x>TIE for x in deltas),
                ties=sum(abs(x)<=TIE for x in deltas),losses=sum(sign*x< -TIE for x in deltas),
                **uncertainty(groups,stanford))


def comparisons():
    for model in ("Z3/","Z5/"):
        for a,b in [("C0","A0"),("A0","one"),("A7","A0"),("A4","A0"),
                    *((f"A{i}","C0") for i in range(1,8)),
                    *(("A7",m) for m in ("A4","A5","A6","single","gaussian","roll","shift","hard")),
                    *((m,"A7") for m in ("rectangle","mixed","height","hard","gaussian")),
                    *((m,"A0") for m in ("rectangle","mixed","height","hard","gaussian"))]:
            yield model+a+" - "+model+b,{model+a:1,model+b:-1}
        for ref in ("Poly/room","Poly/stock","Poly/joint","C/C1","C/C2"):
            for arm in (("A0","C0","A4") if ref=="Poly/room" else ("A0","C0","A7","rectangle","hard")):
                yield model+arm+" - "+ref,{model+arm:1,ref:-1}
        for mask,tag in enumerate(("","distribution","edges","distribution*edges","axis",
                                   "distribution*axis","edges*axis","distribution*edges*axis")):
            if mask:
                count = bin(mask).count("1")
                weights = {model+arm:(-1)**bin(mask & ~i).count("1") / 2**(3-count)
                           for i,arm in enumerate(FACTORIAL)}
                yield model+tag,weights
    for arm in ("A0","C0","A4","A7"):
        yield "Z5/"+arm+" - Z3/"+arm,{"Z5/"+arm:1,"Z3/"+arm:-1}
    for ref in ("Poly/stock","Poly/joint"):
        yield ref+" - Poly/room",{ref:1,"Poly/room":-1}


def summarize(rows,scope):
    vals,meta,seeds = collapse(rows,scope)
    stanford = rows[0]["split"] in ("stanford","expanded")
    sizes = defaultdict(set)
    for u,r in sorted(meta.items()):
        sizes["all"].add(u)
        if stanford:
            sizes[r["group"]].add(u)
        if scope.endswith("_room"):
            sizes["more_than_two" if r["available"]>2 else "two_or_less"].add(u)
            if r["available"]>=2:
                sizes["multi"].add(u)
            elif r["available"]==1:
                sizes["single"].add(u)
            if r.get("shape") in ("rectangle","complex"):
                sizes[r["shape"]].add(u)
            if stanford:
                sizes["office" if ":office_" in u else "nonoffice"].add(u)
    metrics = [m for m in METRICS if any(m in r and r[m] is not None for r in rows)]
    summary,pairs = [],[]
    for sub,users in sizes.items():
        ids = sorted(users)
        for name,scores in sorted(vals.items()):
            res = dict(scope=scope,subset=sub,method=name,n=len(ids))
            for metric in metrics:
                xs = [scores.get(u,{}).get(metric) for u in ids]
                res[metric] = mean(xs)
                res[metric+"_n"] = sum(x is not None for x in xs)
            summary.append(res)
        for label,c in comparisons():
            if c.keys()-vals.keys():
                continue
            if sub!="all" and not (label.startswith(("Z3/A7 - ","Z3/A4 - ","Z3/rectangle - ")) and
                                    label.split()[-1] in ("Z3/A4","Z3/C0","Z3/A0","Poly/stock","Poly/room","Poly/joint")):
                continue
            for m in metrics if sub=="all" and len(c)==2 else ("iou2d",):
                row = contrast(vals,meta,ids,c,m,stanford)
                pairs.append(dict(scope=scope,subset=sub,contrast=label,metric=m,**row))
    return summary,pairs,seeds
