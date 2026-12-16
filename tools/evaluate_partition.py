"""Validate real transfer, freeze OOF gain, and evaluate the all-view / fixed-four study."""
import argparse
import fcntl
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import torch

if __name__ == "__main__" and torch.cuda.is_available():
    torch.cuda.init()

from portallayout.continuation.inputs import SEEDS, read
from portallayout.partition import ROOT, data, inference, study, training
from tools.train_partition import await_data


def wait_for_training(root, seed, args, main_only):
    models = ["joint", "direct", "weak"] if main_only else [a for a in inference.ARMS if a != "shifted"]
    expected = [training.path(root, a, seed) for a in models]
    if not main_only:
        expected += [training.path(root, "joint", seed, fold) for fold in range(5)]
    last = None
    start = time.monotonic()
    while True:
        pending = [folder.name for folder in expected if not (folder / "complete.json").exists()]
        if not pending:
            return
        if not args.wait or time.monotonic() - start > 24 * 3600:
            raise RuntimeError("Incomplete training, rerun after completion: " + str(pending))
        if pending != last:
            print("waiting for", seed, pending, flush=True)
            last = pending
        time.sleep(15)


def evaluate(args):
    root = args.root
    m = read(root / "manifest.json")
    if m != data.build_manifest():
        raise RuntimeError("Population changed")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        for seed in args.seeds:
            wait_for_training(root, seed, args, main_only=True)
            await_data(root, ["source", "weak"], args.wait)
            study.transfer_validation(root, m, seed, args.device, pool)
        if args.stage == "validation":
            return
        for seed in args.seeds:
            wait_for_training(root, seed, args, main_only=False)
            await_data(root, ["evaluation", "floor"], args.wait)
            study.test(root, m, seed, args.device, pool)
    if set(args.seeds) == set(SEEDS):
        from portallayout.partition.report import make_report
        make_report(root)
    print("evaluation complete", args.seeds, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--stage", choices=("validation", "all"), default="all")
    parser.add_argument("--wait", action="store_true", help="Follow in-progress training")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with (args.root / "evaluation.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args)


if __name__ == "__main__":
    main()
