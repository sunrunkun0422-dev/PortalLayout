"""Paired, ray-weighted error differences with house-level resampling."""
import argparse
import csv
from pathlib import Path

import numpy as np

from portallayout.evaluation import wall_report
from portallayout.evaluation.benchmark_statistics import _weights


def paired(runs_a, runs_b):
    seeds = sorted(runs_a.keys() & runs_b.keys())
    runs = [r[s] for r in (runs_a, runs_b) for s in seeds]
    uids = sorted(set.intersection(*(set(r) for r in runs)))
    homes = sorted({u.split("/")[0] for u in uids})
    sums = np.zeros((len(homes), 6))
    for uid in uids:
        vals = [r[uid] for r in runs]
        valid, hard = vals[0]["n_valid"], vals[0]["n_hard"]
        if not all((v["n_valid"],v["n_hard"]) == (valid,hard) for v in vals):
            raise ValueError("Changed ray masks for "+uid)
        def diff(k):
            return np.mean([runs_a[s][uid][k]-runs_b[s][uid][k] for s in seeds])
        sums[homes.index(uid.split("/")[0])] += (hard,valid-hard,valid,
            diff("rescued"),diff("damaged"),diff("mae_m")*valid if valid else 0)
    # Recompute both the numerator and the denominator under each house draw.
    draws = _weights(len(homes)) @ sums
    total = sums.sum(axis=0)
    for i,metric in enumerate(("rescue_pp","damage_pp","mae_mm")):
        scale = 100 if i<2 else 1000
        subset = draws[draws[:,i]>0]
        low,high = np.percentile(scale*subset[:,3+i]/subset[:,i],[2.5,97.5])
        yield dict(metric=metric,rooms=len(uids),homes=len(homes),seeds=",".join(map(str,seeds)),
                   rays=int(total[i]), delta=scale*total[3+i]/total[i], low=low,high=high)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    results=[]
    for split in ("selection_2","selection_4","calibration_2","calibration_4"):
        for a,b in wall_report.COMPARISONS:
            runs = [wall_report.samples(args.scores,k,split) for k in (a,b)]
            if runs[0].keys() & runs[1].keys():
                results.extend(dict(split=split, left=a,right=b,**row) for row in paired(*runs))
    if results:
        with args.out.open("w",encoding="utf-8-sig",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)


if __name__ == "__main__":
    main()
