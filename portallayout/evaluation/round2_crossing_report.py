"""Paired matched-prior contrasts. Both heads always use the very same seeds and rooms."""
from collections import defaultdict

import numpy as np

from portallayout.continuation import inputs
from portallayout.evaluation import wall_report as table
from portallayout.evaluation.benchmark_statistics import _weights

ARMS = [f"{arm}_{tag}" for arm in ("Z5","Z6") for tag in ("true","none","roll")]
PAIRS = [(f"Z6_{t}",f"Z5_{t}") for t in ("true","none","roll")]
PAIRS += [(arm+"_true",arm+"_"+tag) for arm in ("Z5","Z6") for tag in ("none","roll")]
INTERACTIONS = [("Z6_true","Z6_"+tag,"Z5_true","Z5_"+tag) for tag in ("none","roll")]
SPLITS = ("selection_2","selection_4","calibration_2","calibration_4","stanford_2","test_2","test_4")


def _subtract(a,b):
    return {uid:(x-b[uid] if x is not None and b.get(uid) is not None else None)
            for uid,x in a.items()}


def _name(arms):
    if len(arms)==2:
        return " - ".join(arms)
    return f"({arms[0]} - {arms[1]}) - ({arms[2]} - {arms[3]})"


def contrast(data, arms, seeds, split, fit):
    values = [table.rooms(data[arm],seeds,fit) for arm in arms]
    if len(arms)==4:
        values = [_subtract(values[0],values[1]),_subtract(values[2],values[3])]
    summary,diffs = table.contrast(*values,split,fit,_name(arms),seeds)
    # Bonferroni 97.5% intervals for two primary claims (solver and crossing).
    summary.update(low_975=None,high_975=None)
    if not split.startswith("stanford") and summary["groups"]>1:
        groups = defaultdict(list)
        for uid,x in diffs.items():
            groups[uid.split("/")[0]].append(x)
        counts = [[sum(xs),len(xs)] for _,xs in sorted(groups.items())]
        sample = _weights(len(groups)) @ np.asarray(counts)
        lo,hi = np.percentile(sample[:,0]/sample[:,1],[1.25,98.75])
        summary.update(low_975=lo,high_975=hi)
    return summary


def _counts(row):
    valid = row["n_valid"]
    return (row["n_hard"],valid-row["n_hard"],valid,
            row["rescued"],row["damaged"],(row["mae_m"] or 0)*valid)


def _rays(data, arms, seeds, split, tag):
    """Compute differences and interactions on aggregated ray outcomes by house."""
    grouped = defaultdict(lambda:np.zeros(6))
    rows = [data[arm][seed] for arm in arms for seed in seeds]
    common = set.intersection(*(set(r) for r in rows))
    for uid in sorted(common):
        counts = np.array([_counts(row[uid] if tag=="all" else row[uid][tag]) for row in rows])
        if not (counts[:,:3]==counts[0,:3]).all():
            raise ValueError(f"Different ray denominators in {uid}")
        groups = counts[:,3:].reshape(len(arms),len(seeds),3).mean(axis=1)
        change = groups[0]-groups[1]
        if len(arms)==4:
            change -= groups[2]-groups[3]
        group = uid.split(":")[0] if split.startswith("stanford") else uid.split("/")[0]
        grouped[group] += np.r_[counts[0,:3],change]
    x = np.array([v for _,v in sorted(grouped.items())])
    total = x.sum(axis=0)
    stanford = split.startswith("stanford")
    sample = total-x if stanford else _weights(len(x)) @ x
    for i,k in enumerate(("rescue_pp","damage_pp","mae_mm")):
        scale = 100 if i<2 else 1000
        effect = scale*total[3+i]/total[i] if total[i] else None
        mask = sample[:,i]>0
        draws = scale*sample[mask,3+i]/sample[mask,i]
        lo = hi = low_omit = high_omit = None
        if len(x)>1 and len(draws):
            if stanford:
                low_omit,high_omit = draws.min(),draws.max()
            else:
                lo,hi = np.percentile(draws,[2.5,97.5])
        yield dict(split=split,name=_name(arms),tag=tag,metric=k,seeds=",".join(map(str,seeds)),
                   rooms=len(common),groups=len(x),rays=int(total[i]),delta=effect,
                   low=lo,high=hi,omit_min=low_omit,omit_max=high_omit)


def write(root):
    summaries,individual,pairs,interactions,per_seed,rays = [],[],[],[],[],[]
    scores = root/"scores"
    for split in SPLITS:
        runs, strata = defaultdict(dict),defaultdict(dict)
        for arm in ARMS:
            for seed in inputs.SEEDS:
                folder = scores/f"{arm}_{seed}"
                marker = folder/"evaluated.json"
                if not marker.exists() or split not in inputs.read(marker)["splits"]:
                    continue
                runs[arm][seed] = inputs.read(folder/(split+".json"))
                if not split.startswith("stanford"):
                    strata[arm][seed] = inputs.read(folder/"strata"/(split+".json"))
                individual.append(table.estimate({seed:runs[arm][seed]},split,arm))
            if arm in runs:
                summaries.append(table.estimate(runs[arm],split,arm))
        for arms in PAIRS+INTERACTIONS:
            if not all(a in runs for a in arms):
                continue
            seeds = [seed for seed in inputs.SEEDS if all(seed in runs[a] for a in arms)]
            if not seeds:
                continue
            for fit in ("one","five"):
                vals = contrast(runs,arms,seeds,split,fit)
                (pairs if len(arms)==2 else interactions).append(vals)
                per_seed.extend(contrast(runs,arms,[s],split,fit) for s in seeds)
            rays.extend(_rays(runs,arms,seeds,split,"all"))
            if strata:
                for tag in ("positive","negative","unknown"):
                    rays.extend(_rays(strata,arms,seeds,split,tag))
    out = root/"tables"
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("summary",summaries),("seeds",individual),("pairs",pairs),
                      ("interaction",interactions),("seed_pairs",per_seed),("rays",rays)):
        tmp = out/(name+".tmp")
        table._csv(tmp,rows)
        tmp.replace(out/(name+".csv"))
