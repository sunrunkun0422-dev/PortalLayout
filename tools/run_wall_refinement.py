"""Predict and persist the complete factorial design; scoring is a separate process."""
import argparse
import fcntl
from pathlib import Path
from portallayout.continuation import inputs,round2_run


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    splits=(*round2_run.PAIRED,"expanded","floors")
    p.add_argument("--splits",nargs="+",choices=splits,default=splits)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--limit",type=int)
    p.add_argument("--label",default="geometry")
    p.add_argument("--seeds",nargs="+",type=int,default=list(inputs.SEEDS))
    args=p.parse_args()
    if not args.limit and args.seeds!=list(inputs.SEEDS):
        p.error("A full benchmark requires the registered seeds")
    with (args.root/("preview.lock" if args.limit else "evaluate.lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        round2_run.run(args)
