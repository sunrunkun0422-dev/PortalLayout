"""Cache only prediction-side data. Reusing an output requires the original contract."""
import argparse
from pathlib import Path
from portallayout.continuation import relation_inputs as data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=data.DEFAULT)
    p.add_argument("--role", choices=["fresh","train","selection","calibration","test","strict","stanford","stanford_two"],required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=data.SEEDS)
    p.add_argument("--limit",type=int)
    p.add_argument("--folds",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    a=p.parse_args()
    if a.folds:
        if a.role!="train":
            p.error("Only the original Z3 training houses require out-of-fold inference")
        from portallayout.engine.relation_folds import load_fold
        for fold in range(5):
            load_fold(a.folds,fold,tuple(a.seeds),a.device)
        a.seeds=tuple(a.seeds)
    data.prepare(a.root,a.role,a.seeds,a.device,a.limit,a.folds)


if __name__=="__main__":
    main()
