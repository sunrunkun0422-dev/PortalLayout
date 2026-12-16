"""Resume the full predeclared training sequence, including secondary controls."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

from .common import ROOT, save_json
from .evaluate import MAIN, EXTRA, frozen_models


def run(root, module, *args):
    command = [sys.executable, "-u", "-m", "experiments.polylayout_continuation." + module,
               "--root", str(root), *args]
    print("Starting", module, args, flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--after-main", action="store_true",
                        help="Wait for an already running train process to release its lock.")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "study.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.after_main:
        with (root / "training.lock").open("a") as training:
            fcntl.flock(training, fcntl.LOCK_EX)
    else:
        if not (root / "manifest.json").is_file():
            run(root, "data")
        run(root, "train")
    save_json(root / "freeze_main.json", frozen_models(root, MAIN))
    run(root, "train", "--seeds", "123", "--arms", "shift")
    for fraction in (".1", ".25", ".5"):
        run(root, "train", "--seeds", "123", "--arms", "T4", "--fraction", fraction)
    if not (root / "visual_source.json").is_file():
        run(root, "visual")
    run(root, "train", "--seeds", "123", "--arms", "T4", "--visual")
    save_json(root / "freeze_all.json", frozen_models(root, MAIN + EXTRA))
    print("All source-selected checkpoints are frozen.", flush=True)


if __name__ == "__main__":
    main()
