"""Run source-only gain calibration independently of the (slower) ablations.

Use before full scoring. The main evaluation entry point verifies the identical
frozen inputs and reuses the saved folds, or creates them itself if absent.
"""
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
from portallayout.partition import ROOT, data, study, training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.root
    manifest = read(root / "manifest.json")
    if manifest != data.build_manifest():
        raise RuntimeError("Mismatched manifest")
    with (root / "calibration.lock").open("a") as handle, ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in args.seeds:
            start = time.monotonic()
            while True:
                # Once all controls have trained, the main evaluator owns this seed.
                if all((training.path(root, k, seed) / "complete.json").exists()
                       for k in ("geometry", "visual", "boundary", "implicit")):
                    break
                if all((training.path(root, "joint", seed, i) / "complete.json").exists()
                       for i in range(5)):
                    for mode in study.MODES:
                        study.calibrate(root, manifest, seed, mode, "cuda", pool)
                    break
                if not args.wait or time.monotonic() - start > 7200:
                    raise RuntimeError("Missing cross-fitted models")
                time.sleep(15)


if __name__ == "__main__":
    main()
