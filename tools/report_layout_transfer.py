"""Render independent preview and frozen transfer tables."""
import argparse
from pathlib import Path

from portallayout.evaluation.wall_report import write


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    for src, dst in (("scores", "full"), ("preview", "pilot")):
        if (args.root/src).exists():
            write(args.root/src, args.out/dst, src=="preview")
