"""Export matched, single-room PolyLayout baselines for the second study."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

from portallayout.evaluation import round2_poly as runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--splits", nargs="+", choices=runner.SPLITS, default=runner.SPLITS)
    p.add_argument("--limit", type=int, help="First N rooms of each split, resumable")
    p.add_argument("--prepare-only", action="store_true", help="Index views and reuse B0 without the GPU")
    p.add_argument("--batch-size", type=int, default=16, help="Independent rooms per GPU process")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        request = json.load(sys.stdin)
        runner._worker(args.root/"poly", request["jobs"], request["spec"], "cuda")
        return
    if (args.limit is not None and args.limit <= 0) or args.batch_size <= 0:
        p.error("Limits and batch size must be positive")
    args.root.mkdir(parents=True,exist_ok=True)
    with (args.root/"round2_poly.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.run(args.root, args.splits, args.limit, args.prepare_only, args.batch_size)


if __name__ == "__main__":
    main()
