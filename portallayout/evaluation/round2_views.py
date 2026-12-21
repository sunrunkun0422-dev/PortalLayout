"""Paired additional-view effects with matched PolyLayout adapters."""
from collections import defaultdict
import csv
import gzip

from portallayout.evaluation import benchmark_cases as bc, benchmark_geometry as geo
from portallayout.evaluation import round2_benchmark as benchmark, round2_statistics as stats


def read_scores(out,scope):
    from_file=defaultdict(lambda:defaultdict(dict))
    meta={}
    with gzip.open(out/(scope+".csv.gz"),"rt",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            u=r["uid"]
            name=stats.key(r)
            t=(r["draw"],int(r["seed"]))
            inner=from_file[name][u]
            if t in inner:
                raise ValueError("Duplicate seed or draw "+u)
            inner[t]=float(r["iou2d"]) if r["iou2d"] else None
            meta[u]=dict(group=r["group"],available=int(r["available"]))
    results={}
    for name,rows in from_file.items():
        seeds=(0,) if name.startswith("Poly/") else stats.SEEDS
        n=5 if scope.startswith("strict") else 1
        results[name]={}
        for u,r in rows.items():
            if len(r)!=len(seeds)*n or any(sum(i==seed for d,i in r)!=n for seed in seeds):
                raise ValueError("Incomplete view contrast "+name+u)
            results[name][u]=dict(iou2d=stats.mean(r.values(),complete=True))
    return results,meta


def stanford_control(two,meta):
    """Separate official two-view performance from change under the variable-view implementation."""
    manifest=bc.read(bc.DEFAULT_ROOT/"manifest.json")
    two["Poly/joint"]={}
    for group in sorted({m["group"] for m in meta.values()}):
        case=benchmark._case("stanford/"+group+"/two_1",manifest)
        full=benchmark._case("stanford/"+group+"/all",manifest)
        truth=geo.truth(case)
        for model,arm,_,preds,_ in benchmark._original(case):
            if model!="Poly":
                continue
            for uid,views in case["rooms"].items():
                bc.check(full["rooms"][uid][:2]==views,"Different official views "+uid)
                x=geo._planar(geo._footprint(preds[uid]),geo._footprint(truth[uid]))["iou2d"]
                if arm=="stock":
                    bc.check(abs(two["Poly/stock"][uid]["iou2d"]-x)<1e-6,"Stock mismatch "+uid)
                else:
                    two["Poly/joint"][uid]=dict(iou2d=x)


def evaluate(out,scope,larger,smaller):
    more,big_meta=read_scores(out,larger)
    two,meta=read_scores(out,smaller)
    stanford=scope=="stanford"
    strict=smaller.startswith("strict")
    bc.check(meta.keys()<=big_meta.keys() and all(big_meta[k]==r for k,r in meta.items()),"Changed rooms")
    if not strict:
        bc.check(meta.keys()==big_meta.keys(),"Different populations")
    if stanford:
        stanford_control(two,meta)
    planned={"all":sorted(meta)}
    if stanford:
        for label,add in (("additional",True),("unchanged",False)):
            planned[label]=sorted(u for u,v in meta.items() if (v["available"]>2)==add)
    methods={m:m for m in ("Z3/A0","Z3/A4","Z3/A7","Z5/A0","Z5/A4","Z5/A7")}
    poly="Poly/joint" if stanford or strict else "Poly/room"
    if stanford or strict:
        methods["C/C2"]="C/C1"
    if poly in two and poly in more:
        methods[poly]=poly
    results=[]
    for sub,ids in planned.items():
        for name,old in methods.items():
            vals={"a":more[name],"b":two[old]}
            coeff={"a":1,"b":-1}
            field=dict(scope=scope,subset=sub,method=name,more=larger,two=smaller)
            res=stats.contrast(vals,meta,ids,coeff,"iou2d",stanford)
            results.append(dict(**field,quantity="added_views",**res))
            if name!=poly and poly in methods:
                vals.update(c=more[poly],d=two[poly])
                row=stats.contrast(vals,meta,ids,dict(coeff,c=-1,d=1),"iou2d",stanford)
                # x = (ours_more - ours_two) - (poly_more - poly_two).
                # Only the net paired interaction has a physical interpretation.
                row.update(left=None,right=None)
                results.append(dict(**field,quantity="added_views_minus_"+poly,**row))
    return results
