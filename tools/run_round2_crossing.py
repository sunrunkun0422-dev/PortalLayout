"""Six matched crossing controls, sequential checkpoints, held-out room scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing
from pathlib import Path

from portallayout.continuation import inputs, round2_crossing as study
from portallayout.evaluation import round2_crossing_report as report


def run(args, root):
    inputs.save(root/"status.json",dict(stage="loading",limit=args.limit))
    data,fingerprints = study.training_data(args.source,args.device,args.limit)
    spec = study.contract(args.source,args.device,args.limit,args.epochs,fingerprints)
    path = root/"run.json"
    if path.exists() and inputs.read(path)!=spec:
        raise ValueError("Training contract changed. Specify a distinct output root.")
    inputs.save(path,spec)
    completed = []
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed in args.seeds:
            for arm,tag in study.TRIALS:
                trial = dict(spec,arm=arm,labels=tag,seed=seed)
                done = study.fit(root,data,trial,pool)
                study.evaluate(root,args.source,done,trial,pool,args.test_cache)
                completed.append(done)
                inputs.save(root/"completed.json",completed)
                report.write(root)
    inputs.save(root/"status.json",dict(stage="finished",count=len(completed),seeds=args.seeds,
                                        limit=args.limit,epochs=args.epochs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--test-cache",type=Path,help="Add full 362-room test pairs from a separate wide cache")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--epochs",type=int,default=60)
    p.add_argument("--limit",type=int,help="Small training and selection preview only")
    p.add_argument("--seeds",type=int,nargs="+",choices=inputs.SEEDS,default=list(inputs.SEEDS))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--report-only",action="store_true")
    args=p.parse_args()
    if args.epochs<1 or args.workers<1 or (args.limit is not None and args.limit<1):
        p.error("Specify positive epochs, workers, and sample counts")
    root = args.root/"crossing"
    root.mkdir(parents=True,exist_ok=True)
    with (root/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.report_only:
            report.write(root)
            return
        try:
            run(args,root)
        except Exception as exc:
            inputs.save(root/"status.json",dict(stage="failed",error=str(exc)))
            raise


if __name__=="__main__":
    main()
