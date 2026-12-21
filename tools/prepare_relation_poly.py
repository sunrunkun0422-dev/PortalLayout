"""Prepare the frozen PolyLayout multi-view baseline for training-side ZInD floors."""
import argparse
from pathlib import Path

from portallayout.continuation import relation_inputs as source
from portallayout.engine import relation_poly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=source.DEFAULT)
    parser.add_argument("--role", choices=relation_poly.ROLES, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    relation_poly.prepare(args.root, args.role, args.limit)


if __name__ == "__main__":
    main()
