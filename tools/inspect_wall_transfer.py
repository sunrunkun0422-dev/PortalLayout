"""Post-hoc source diagnosis of the ordered head at a fixed fitting phase."""
import argparse
from pathlib import Path

import numpy as np
from portallayout.continuation import inputs, module_study
from portallayout.evaluation import benchmark_geometry as geo, wall_report
from portallayout.evaluation.benchmark_statistics import _weights
from tools.measure_wall_rays import paired


def differential_rescue(positive, negative):
    """Use the very same home draws on both structural groups."""
    houses = sorted({u.split("/")[0] for u in positive[0]})
    counts = np.zeros((len(houses),2,2))
    for j, (base, ordered) in enumerate((positive,negative)):
        for u,r in base.items():
            counts[houses.index(u.split("/")[0]),j] += (r["n_hard"], ordered[u]["rescued"]-r["rescued"])
    def diff(x):
        rates = x[...,1]/x[...,0]
        return 100*(rates[...,0]-rates[...,1])
    draws = (_weights(len(houses)) @ counts.reshape(len(houses),-1)).reshape(-1,2,2)
    lo,hi = np.percentile(diff(draws[(draws[...,0]>0).all(1)]), [2.5,97.5])
    totals = counts.sum(axis=0)
    return dict(positive_net=int(totals[0,1]),negative_net=int(totals[1,1]),
                interaction_pp=diff(totals),low=lo,high=hi)


def inspect(root, out, seed):
    contrasts, strata, records, interaction = [], [], [], []
    for views in (2,4):
        key = f"selection_{views}"
        dirs = [root/f"{arm}_{seed}" for arm in ("Z5","Z6")]
        runs = [inputs.read(d/(key+".json")) for d in dirs]
        buckets = {k:[{},{}] for k in ("positive","negative","unknown")}
        observations = inputs.old.OBSERVATIONS
        with np.load(dirs[0]/"depths"/(key+".npz")) as z5, np.load(dirs[1]/"depths"/(key+".npz")) as z6:
            for uid in inputs.groups()["selection"]:
                room = inputs.old.read_room(inputs.old.ROOT, uid, (*observations,*inputs.old.LABELS,"polygon"))
                obs = {k:room[k][:views] for k in observations}
                a,b = [run[uid] for run in runs]
                # Hold Z5's sampling index, re-fit with Z6's predicted depths.
                if a["choice"] == b["choice"]:
                    fixed = b["five"]
                elif a["choice"] == -1:
                    fixed = None
                else:
                    fit = module_study.five_fits(obs,z6[uid])[a["choice"]]
                    polygon = fit["polygon"] if fit["status"]=="ok" else None
                    fixed = geo._planar(geo._footprint(dict(xy=polygon)),
                                        geo._footprint(dict(xy=room["polygon"].tolist())))["iou2d"]
                records.append(dict(uid=uid,views=views,seed=seed,choice5=a["choice"],choice6=b["choice"],
                                    z5=a["five"],z6_at_z5=fixed,z6=b["five"]))
                gt, valid, tag = (room[k][:views] for k in ("gt","valid","continuation"))
                valid = valid & np.isfinite(gt) & (gt>0)
                hard = (abs(obs["near"]-gt)>.25) & (abs(obs["far"]-gt)>.25)
                for i,z in enumerate((z5,z6)):
                    error = abs(z[uid]-gt)
                    for name, cond in (("positive",tag==1),("negative",tag==0),("unknown",(tag!=0)&(tag!=1))):
                        m = valid & cond
                        buckets[name][i][uid] = dict(n_valid=int(m.sum()),n_hard=int((m&hard).sum()),
                            rescued=int((m&hard&(error<=.25)).sum()),damaged=int((m&~hard&(error>.25)).sum()),
                            mae_m=error[m].mean(dtype=np.float64) if m.any() else None)
        for label,(ba,bb) in buckets.items():
            strata.extend(dict(views=views,tag=label,**x) for x in paired({seed:bb},{seed:ba}))
        interaction.append(dict(views=views,seed=seed,**differential_rescue(buckets["positive"],buckets["negative"])))
        rows = [r for r in records if r["views"]==views and all(r[k] is not None for k in ("z5","z6_at_z5","z6"))]
        for lhs,rhs in [("z6_at_z5","z5"),("z6","z6_at_z5"),("z6","z5")]:
            l,r = [{row["uid"]:row[k] for row in rows} for k in (lhs,rhs)]
            stats,_ = wall_report.contrast(l,r,key,"five",lhs+" - "+rhs,[seed])
            contrasts.append(dict(switched=sum(x["choice5"]!=x["choice6"] for x in rows),**stats))
    for name,data in (("phases",records),("phase_differences",contrasts),("crossing_strata",strata),
                      ("interaction",interaction)):
        wall_report._csv(out/(name+".csv"),data)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=123)
    args=p.parse_args()
    inspect(args.scores,args.out,args.seed)
