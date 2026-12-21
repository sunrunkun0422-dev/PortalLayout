"""Rebuild a round-two report, optionally following the three independently resumable jobs."""
import argparse
import fcntl
from pathlib import Path
import time

from portallayout.evaluation import round2_scores as scores, round2_report, round2_gallery


def refresh(root,out,status,workers,cached=None):
    if cached is None:
        summary,pairs,paired=scores.evaluate(root,out,status,workers)
        if paired:
            round2_gallery.render(root,out,paired)
    else:
        summary,pairs=cached
    round2_report.report(root,out,status,summary,pairs)
    print("Published",out,status,flush=True)
    return summary,pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    root,out=args.root,args.out
    out.mkdir(parents=True,exist_ok=True)
    with (root/"score.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=cached=None
        while True:
            status=scores.ready(root)
            if previous!=status:
                if previous is None or any(v!=previous[k] for k,v in status.items()
                                           if k not in ("crossing","cross_end")):
                    cached=None
                cached=refresh(root,out,status,args.workers,cached)
                previous=status
            if not args.watch or (all(status.values()) and status["crossing"]==18):
                return
            time.sleep(60)


if __name__=="__main__":
    main()
