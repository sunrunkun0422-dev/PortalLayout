"""Fit five household-disjoint Z3 folds using the frozen mixed-view protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

from portallayout.continuation import inputs, relation_inputs as data
from portallayout.engine import relation_folds as training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data.DEFAULT)
    parser.add_argument("--seeds", nargs="+", type=int, choices=data.SEEDS, default=list(data.SEEDS))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Small preview only, saved under smoke/folds")
    parser.add_argument("--epochs", type=int, default=training.EPOCHS)
    args = parser.parse_args()
    if args.workers < 1 or args.epochs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Workers, epochs and room limit must be positive")
    if args.limit is None and args.epochs != training.EPOCHS:
        parser.error("Use --limit for a preview with a shorter training schedule")
    if len(set(args.folds)) != len(args.folds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Each fold and seed must occur once")
    folds = (args.root/"smoke" if args.limit else args.root)/"folds"
    with data.lock(folds, "training"):
        try:
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                training.run(folds, args.folds, args.seeds, args.device, pool, args.limit, args.epochs)
        except Exception as exc:
            inputs.save(folds/"status.json", dict(stage="failed", error=str(exc)))
            raise


if __name__ == "__main__":
    main()
