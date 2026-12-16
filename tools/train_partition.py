"""Run the resumable two-region transfer study in its own immutable output root."""
import argparse
import fcntl
from pathlib import Path
import time

import torch

if __name__ == "__main__" and torch.cuda.is_available():
    torch.cuda.init()

from portallayout.continuation.inputs import SEEDS, read, save
from portallayout.partition import ROOT, data, training


def await_data(root, groups, wait):
    cache = root / "cache"
    expected = read(cache / "contract.json")["jobs"]
    for group in groups:
        start = time.monotonic()
        while True:
            index = cache / (group + ".json")
            available = read(index) if index.exists() else {}
            if set(available) == set(expected[group]):
                break
            if not wait or time.monotonic() - start >= 7200:
                raise RuntimeError("Incomplete preparation for " + group)
            print("waiting for", group, len(available), "/", len(expected[group]), flush=True)
            time.sleep(30)


def train(args):
    root = args.root
    m = data.build_manifest()
    manifest = root / "manifest.json"
    if manifest.exists() and read(manifest) != m:
        raise RuntimeError("Household split changed")
    save(manifest, m)
    print("model device", args.device, torch.cuda.get_device_name() if args.device == "cuda" else "",
          "population", {k: len(v) for k, v in m.items()}, flush=True)
    training.run(root, m, "overfit", 123, args.device)
    if args.stage == "overfit":
        return
    await_data(root, ["source"], args.wait)
    for seed in args.seeds:
        training.run(root, m, "joint", seed, args.device)
        training.run(root, m, "direct", seed, args.device)
        await_data(root, ["weak"], args.wait)
        training.run(root, m, "weak", seed, args.device)
    if args.stage == "main":
        return
    # One gate per backbone seed, fit on household-held-out source partitions.
    # Transfer and all ablations use this same frozen decision rule.
    for seed in args.seeds:
        for fold in range(5):
            training.run(root, m, "joint", seed, args.device, fold=fold)
    for seed in args.seeds:
        for arm in ("geometry", "visual", "boundary", "implicit"):
            training.run(root, m, arm, seed, args.device)
    print("training complete", args.seeds, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("overfit", "main", "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--wait", action="store_true", help="Wait for the active RGB cache worker")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "training.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
