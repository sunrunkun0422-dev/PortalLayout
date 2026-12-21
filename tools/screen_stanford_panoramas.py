"""Index the seven local Stanford tar files and align the published cuboid test pairs."""
import argparse
import json
from pathlib import Path

from portallayout.datasets.stanford_panoramas import build


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, default=Path("../2D-3D-Semantics"))
    p.add_argument("--labels", type=Path, default=Path("../MultiViewRoomLayout/dataset/2d3ds"))
    p.add_argument("--poly-labels", type=Path, default=Path("../PolyLayout/pixloc/pixlib/datasets/2d3ds"))
    p.add_argument("--output", type=Path, default=Path("data/PortalLayout-2D3DS-v1"))
    args = p.parse_args()
    if (args.output / "summary.json").exists():
        p.error("A complete screening already exists. Choose a new output path.")
    report = build(args.archives, args.labels, args.poly_labels, args.output)
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
