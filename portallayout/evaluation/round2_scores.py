"""Score immutable prediction files in a separate, CPU-only Python process."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path

from portallayout.evaluation import benchmark_cases as bc, round2_benchmark, round2_paired
from portallayout.evaluation import round2_statistics as stats, round2_metrics
from portallayout.continuation import inputs

PAIRED = {"stanford_2":160,"calibration_2":107,"calibration_4":107,"selection_2":103,
          "selection_4":103,"test_2":362,"test_4":362}


def csv_file(path,rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    path.parent.mkdir(exist_ok=True,parents=True)
    op = gzip.open if path.suffix==".gz" else open
    with op(tmp,"wt",encoding="utf-8-sig",newline="") as stream:
        out = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def cases():
    manifest = bc.read(bc.DEFAULT_ROOT/"manifest.json")
    strict = {"zind/"+s for s in manifest["strict"]}
    return {k:("expanded" if k.startswith("stanford/") else
               "floors" if k.endswith("/all") else "strict")
            for k in manifest["cases"] if k.endswith("/all") or k.rsplit("/",1)[0] in strict}


def ready(root):
    pred = root/"predictions"
    stages = {}
    for split in ("stanford","calibration","selection","test","expanded","floors"):
        path = pred/(split+"_status.json")
        stages[split]=bc.read(path)["stage"] if path.exists() else "pending"
    if "failed" in stages.values():
        raise RuntimeError("Inspect prediction logs and status files "+str(stages))
    status = {name:stages[name.split("_")[0]]=="finished" for name in PAIRED}
    status.update(expanded=stages["expanded"]=="finished",floors=stages["floors"]=="finished")
    for name in PAIRED:
        status["poly_"+name] = ((root/"poly"/(name+".json")).exists() or
             name=="test_4" and (root/"replay/poly/test_4.json").exists())
    done = root/"crossing/completed.json"
    status["crossing"] = len(bc.read(done)) if done.exists() else 0
    status["cross_end"] = (root/"crossing/status.json").exists() and bc.read(root/"crossing/status.json")["stage"]=="finished"
    return status


def worker(job):
    kind,root,key,item = job
    if kind=="benchmark":
        return round2_benchmark.score_case(root,item)
    split,v = key.split("_")
    f = round2_paired.score_group if kind=="rooms" else round2_paired.score_poly_rooms
    return f(root,split,v,item),[]


def score_once(root,pool,kind,key,items):
    dest = root/"metrics"/(kind+"_"+key+".json.gz")
    code = [Path(m.__file__) for m in (round2_metrics,round2_paired,round2_benchmark)]
    stamp = bc.signature([bc.sha(root/"predictions/contract.json"),items,
                          *[bc.sha(f) for f in code],bc.sha(Path(__file__))])
    if dest.exists():
        with gzip.open(dest,"rt") as f:
            data=json.load(f)
        if data["signature"]==stamp:
            return data["rooms"],data["floors"]
    rooms,floors = [],[]
    print("Measuring",kind,key,len(items),flush=True)
    jobs = ((kind,root,key,k) for k in items)
    for a,b in pool.map(worker,jobs):
        rooms.extend(a)
        floors.extend(b)
    if kind=="rooms":
        rooms = [r for r in rooms if r["model"]!="Poly" or r["arm"]!="room"]
    if kind=="poly" and any(r["status"]=="pending" for r in rooms):
        raise ValueError("Incomplete Poly release "+key)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp,"wt",compresslevel=2) as f:
        json.dump(dict(signature=stamp,rooms=rooms,floors=floors),f,allow_nan=False,separators=(",",":"))
    tmp.replace(dest)
    return rooms,floors


def evaluate(root,out,status,workers):
    pred = root/"predictions"
    groups = cases()
    paired = {}
    summary,pairs,seeds,coverage = [],[],[],[]
    def record(key,rows):
        print("Tabulating",key,len(rows),flush=True)
        csv_file(out/(key+".csv.gz"),rows)
        a,b,c = stats.summarize(rows,key)
        summary.extend(a)
        pairs.extend(b)
        seeds.extend(c)
        counts = Counter((stats.key(r),r["status"]) for r in rows)
        coverage.extend(dict(scope=key,method=m,status=s,rows=count) for (m,s),count in sorted(counts.items()))
    with ProcessPoolExecutor(workers) as pool:
        for k,n in PAIRED.items():
            if not status[k]:
                continue
            items = sorted(str(f.relative_to(pred/k).with_suffix("")) for f in (pred/k).rglob("*.json"))
            rows,_ = score_once(root,pool,"rooms",k,items)
            # Publish an independent Poly comparison only after the entire split is frozen.
            have = status["poly_"+k]
            if have:
                extra,_ = score_once(root,pool,"poly",k,items)
                rows.extend(extra)
            expected = 108+(4 if k=="stanford_2" else 0)+int(have)
            by_uid = Counter(r["uid"] for r in rows)
            if len(by_uid)!=n or set(by_uid.values())!={expected}:
                raise ValueError("Expected "+str((n,expected))+" for "+k+" found "+str(Counter(by_uid.values())))
            record(k+"_room",rows)
            paired[k]=rows
        for k,n in [("expanded",7),("floors",248),("strict",70)]:
            if not status["floors" if k=="strict" else k]:
                continue
            items = [key for key,name in groups.items() if name==k]
            if len(items)!=n:
                raise ValueError("Unexpected benchmark size "+k)
            rooms,floors = score_once(root,pool,"benchmark",k,items)
            record(k+"_room",rooms)
            if k!="expanded":
                record(k+"_floor",floors)
    for name,rows in (("summary",summary),("pairs",pairs),("seeds",seeds),("coverage",coverage)):
        csv_file(out/(name+".csv"),rows)
    return summary,pairs,paired
