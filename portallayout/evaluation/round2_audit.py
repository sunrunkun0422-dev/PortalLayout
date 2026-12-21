"""Reproducibility records and paired checks against archived room scores."""
import csv
import gzip
import itertools
from pathlib import Path
import subprocess

from portallayout.continuation import inputs
from portallayout.evaluation import benchmark_cases as bc, round2_scores as scores, round2_statistics as stats
from portallayout.evaluation import round2_effects


def provenance(root,source,out):
    paths = [Path("portallayout")/p for p in ("geometry/wall_refinement.py","models/equal_prior.py",
             "models/wall_posterior.py","continuation/module_study.py","continuation/inputs.py",
             "continuation/layout_runner.py","continuation/wall_features.py","evaluation/wall_inference.py")]
    for d in ("continuation","evaluation"):
        paths.extend(sorted((Path("portallayout")/d).glob("round2_*.py")))
    paths.extend(sorted(Path("tools").glob("*wall_refinement.py")))
    paths.extend(sorted(Path("tools").glob("run_round2_*.py")))
    paths.extend([Path("tools/export_wall_posterior.py"),Path("tools/prepare_wall_features.py"),
                  Path("tools/compare_round2_views.py")])
    manifests = [root/k for k in ("predictions/contract.json","tuning/locked.json","selection/complete.json",
                 "crossing/run.json","poly/contract.json","cache/wide/contract_test.json","cache/wide/index_test.json")]
    manifests += [bc.DEFAULT_ROOT/k for k in ("manifest.json","poly_contract.json","portal_contract.json")]
    manifests += [source/"rooms.json",source/"run.json",inputs.old.ROOT/"manifest.json"]
    datasets=inputs.groups()
    groups={k:sorted({u.split("/")[0] for u in datasets[k]}) for k in ("train","selection","calibration","test")}
    for a,b in itertools.combinations(groups,2):
        bc.check(set(groups[a]).isdisjoint(groups[b]),"Residential overlap "+a+" "+b)
    sample=bc.read(source/"rooms.json")
    for k in ("train","selection","calibration"):
        bc.check(datasets[k]==sample[k],"Changed split "+k)
    locked=bc.read(root/"tuning/locked.json")
    model=bc.read(root/"predictions/contract.json")
    bc.check(model["freeze"]==bc.sha(root/"tuning/locked.json") and
             model["params"]==locked["winner"]["parameters"],"Parameters do not match selection")
    grid = [dict(index=row["index"],sigma_m=row["parameters"][0],edge=row["parameters"][1],
             axis=row["parameters"][2],two=row["iou"]["2"],four=row["iou"]["4"],mean=row["mean"],
             valid_2=row["valid"][0],valid_4=row["valid"][1],selected=row["index"]==locked["winner"]["index"])
             for row in locked["grid"]]
    scores.csv_file(out/"grid.csv",grid)
    weights={}
    for name,h in model["checkpoints"].items():
        folder=source/"visual"/name
        meta=bc.read(folder/"complete.json")
        bc.check(h==meta["sha256"]==bc.sha(folder/"best.pt"),name+" was modified")
        weights[name]=dict(file=str(folder/"best.pt"),sha256=h,epoch=meta.get("best_epoch"))
    protocol=bc.read(root/"poly/contract.json")
    bc.save(out/"provenance.json",dict(
        head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        branch=subprocess.check_output(["git","branch","--show-current"],text=True).strip(),
        code_sha256={str(f):bc.sha(f) for f in paths},inputs_sha256={str(f):bc.sha(f) for f in manifests},
        zind={k:dict(rooms=len(datasets[k]),houses=len(v),houses_sha256=bc.signature(v),
                     ordered_ids_sha256=bc.signature(datasets[k])) for k,v in groups.items()},
        frozen=weights,solver=locked["winner"],poly=protocol,training=bc.read(root/"crossing/run.json")))
    return datasets


def historical(root,source,out,datasets):
    # Previous study used a different fitting pipeline. Compare systems only.
    test=datasets["test"]
    catalog=bc.read(root/"replay/poly/inputs/test.json")
    bc.check(list(catalog)==test,"Unexpected paired test manifest")
    values={}
    old_hashes={}
    for model in ["B0"]+["T2_"+str(s) for s in inputs.SEEDS]:
        path=inputs.old.ROOT/"scores"/(model+".json")
        old=bc.read(path)
        old_hashes[model]=bc.sha(path)
        bc.check(old["contract"]["condition"]=="" and old["contract"]["method"]==model,
                 "Unexpected historical condition")
        kept=[r for r in old["rows"] if r["uid"] in catalog]
        bc.check(len(kept)==len(test) and set(r["uid"] for r in kept)==set(test),"Incomplete archive")
        bc.check(all(catalog[r["uid"]]["ids"]==r["view_ids"] for r in kept),"Unmatched cameras")
        values[model]={r["uid"]:r["iou2d"] for r in kept}
    meta={u:dict(group=u.rsplit("/",1)[0]) for u in test}
    targets={"B0":{u:dict(iou2d=x) for u,x in values["B0"].items()},
             "T2":{u:dict(iou2d=stats.mean((values["T2_"+str(s)][u] for s in stats.SEEDS),complete=True)) for u in test}}
    file=out/"test_4_room.csv.gz"
    if file.exists():
        with gzip.open(file,"rt",encoding="utf-8-sig") as f:
            relevant=[dict(r,iou2d=float(r["iou2d"]) if r["iou2d"] else None)
                      for r in csv.DictReader(f) if r["arm"] in ("A0","A4","A7","room")]
        # Remove other string-valued metric columns before numeric reduction.
        records=[{k:r[k] for k in ("model","arm","uid","draw","seed","split","iou2d")} for r in relevant]
        current=stats.collapse(records,"test_4_room")[0]
        for uid,r in current["Poly/room"].items():
            bc.check(abs(r["iou2d"]-values["B0"][uid])<1e-6,"Historical score mismatch "+uid)
        targets.update(current)
    pairs=[("T2","B0")]+[(m,"T2") for m in targets if m.startswith(("Z3/","Z5/"))]
    rows=[dict(contrast=a+" - "+b,**stats.contrast(targets,meta,test,{a:1,b:-1},"iou2d",False))
          for a,b in pairs]
    scores.csv_file(out/"historical_test4.csv",rows)
    bc.save(out/"historical_sources.json",dict(sha256=old_hashes,rooms=len(test),camera_ids_match=True))
    return rows


def repeat(root,source,out):
    rows=[]
    for split in ("selection_2","selection_4","calibration_2","calibration_4","stanford_2"):
        file=out/(split+"_room.csv.gz")
        if not file.exists():
            continue
        models=bc.read(root/"selection/contract.json")["models"]
        previous={m:bc.read(source/"scores"/m/(split+".json")) for m in models}
        errors={(m,arm):[] for m in models for arm in ("one","A0")}
        with gzip.open(file,"rt",encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                m,arm=r["model"]+"_"+r["seed"],r["arm"]
                if (m,arm) not in errors:
                    continue
                old=previous[m][r["uid"]]["one" if arm=="one" else "five"]
                errors[m,arm].append(abs(float(r["iou2d"])-old))
        for (model,arm),values in errors.items():
            bc.check(len(values)==scores.PAIRED[split] and max(values)<1e-6,
                     "Round one baseline not reproduced "+split+model+arm)
            rows.append(dict(split=split,model=model,arm=arm,n=len(values),max_abs_iou2d=max(values)))
    scores.csv_file(out/"repeat.csv",rows)


def run(root,source,out):
    datasets=provenance(root,source,out)
    repeat(root,source,out)
    if (out/"pairs.csv").exists():
        round2_effects.write(out)
    return historical(root,source,out,datasets)
