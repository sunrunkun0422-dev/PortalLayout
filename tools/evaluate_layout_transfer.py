"""Evaluate completed layout-transfer checkpoints or the frozen T2 reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

from portallayout.continuation import inputs
from portallayout.evaluation.wall_inference import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(inputs.SEEDS))
    splits = ("selection", "calibration", "stanford")
    parser.add_argument("--splits", choices=splits, nargs="+", default=splits)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Preview only the first N selection rooms")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed in args.seeds:
            for arm in args.arms:
                evaluate(args.root, args.cache, args.out, arm, seed, args.splits, args.device, pool, args.limit)


if __name__ == "__main__":
    main()
