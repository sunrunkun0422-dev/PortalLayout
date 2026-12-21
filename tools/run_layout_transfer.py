"""Resumable mixed-view training. Independent runs use independent roots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing
from pathlib import Path

from portallayout.continuation import layout_runner as runner, inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(inputs.SEEDS))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--device", default="cuda", choices=("cpu","cuda"))
    p.add_argument("--micro", default=2, type=int)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root/"training.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            done = []
            for seed in args.seeds:
                for arm in args.arms:
                    result = runner.fit(args.root, args.cache, arm, seed, args.epochs, args.device,
                                        pool, args.micro, args.limit)
                    done.append(result)
                    inputs.save(args.root/"completed.json", done)
            inputs.save(args.root/"status.json", dict(stage="finished", completed=done))


if __name__ == "__main__":
    main()
